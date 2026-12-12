import argparse
import csv
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
TS_ROOT = Path(os.environ.get("DYNAMIC_RAT_ROOT", SCRIPT_DIR)).expanduser().resolve()
ENV_PREFIX = Path(os.environ.get("CONDA_PREFIX", sys.prefix)).expanduser().resolve()
CUDA_HOME = Path(os.environ.get("CUDA_HOME", ENV_PREFIX)).expanduser().resolve()


def prepend_env_paths(name, *paths):
    values = [str(path) for path in paths if Path(path).is_dir()]
    existing = os.environ.get(name)
    if existing:
        values.append(existing)
    if values:
        os.environ[name] = os.pathsep.join(values)


prepend_env_paths("LIBRARY_PATH", ENV_PREFIX / "lib", "/usr/lib/x86_64-linux-gnu")
prepend_env_paths("LD_LIBRARY_PATH", ENV_PREFIX / "lib")
os.environ.setdefault("NVCC", str(CUDA_HOME / "bin" / "nvcc"))
os.environ.setdefault("CUDA_HOME", str(CUDA_HOME))

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer


REPO_ROOT = SCRIPT_DIR / "third_party" / "tokensparse"
MODEL_SNAPSHOT = "0e9e39f249a16976918f6564b8830bc894c89659"
_model_candidates = (
    TS_ROOT / "models" / MODEL_SNAPSHOT,
    Path.home()
    / "model"
    / "models--meta-llama--Llama-3.1-8B-Instruct"
    / "snapshots"
    / MODEL_SNAPSHOT,
)
DEFAULT_MODEL = os.environ.get(
    "MODEL_PATH",
    str(next((path for path in _model_candidates if path.is_dir()), _model_candidates[0])),
)
sys.path = [p for p in sys.path if Path(p or ".").resolve() != SCRIPT_DIR]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.ruler.score import DATASET_TO_METRIC, postprocess_pred


TASKS = [
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
    "vt",
    "cwe",
    "fwe",
    "qa_1",
    "qa_2",
]

TASK_TO_MAX_NEW_TOKENS = {
    "niah_single_1": 128,
    "niah_single_2": 128,
    "niah_single_3": 128,
    "niah_multikey_1": 128,
    "niah_multikey_2": 128,
    "niah_multikey_3": 128,
    "niah_multiquery": 128,
    "niah_multivalue": 128,
    "cwe": 120,
    "fwe": 50,
    "vt": 30,
    "qa_1": 32,
    "qa_2": 32,
}

MODEL_TO_MAX_LENGTH = {
    "meta-llama/Llama-2-7b-chat-hf": 4096,
    "meta-llama/Meta-Llama-3-8B-Instruct": 8192,
    "meta-llama/Llama-3.1-8B-Instruct": 131072,
    "meta-llama/Llama-3.2-1B-Instruct": 131072,
    "meta-llama/Llama-3.2-3B-Instruct": 131072,
    "mistralai/Mistral-Nemo-Instruct-2407": 131072,
    "mistralai/Ministral-8B-Instruct-2410": 131072,
    "Qwen/Qwen2.5-7B-Instruct": 131072,
}


def seed_everything(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_model_and_tokenizer(args):
    import sglang as sgl

    # Match Token-Sparse-Attention/utils/utils.py exactly. In particular, the
    # final model input IDs must not depend on SGLang's tokenizer defaults.
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        device_map="auto",
        use_fast=False,
        legacy=False,
        trust_remote_code=True,
    )
    model = sgl.Engine(
        attention_backend="flashinfer",
        model_path=args.model,
        base_gpu_id=args.base_gpu_id,
        disable_cuda_graph=True,
        enable_torch_compile=False,
        mem_fraction_static=args.mem_fraction_static,
        disable_radix_cache=True,
        chunked_prefill_size=args.chunked_prefill_size,
    )
    return model, tokenizer


def read_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def count_jsonl(path):
    if not path.exists():
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


class SparseKKeepStatsReader:
    def __init__(self, path, tau, sparse_layers, full_attention_baseline=False):
        self.path = None if path is None else Path(path)
        self.tau = float(tau)
        self.sparse_layers = tuple(int(layer) for layer in sparse_layers)
        self.full_attention_baseline = bool(full_attention_baseline)
        self.offset = 0
        self.pending = {}

    def _read_new_records(self):
        if self.path is None or not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as f:
            f.seek(self.offset)
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                request_id = str(record.get("request_id"))
                self.pending.setdefault(request_id, []).append(record)
            self.offset = f.tell()

    def consume(self, request_id, sequence_len):
        if self.full_attention_baseline or self.tau <= 0.0:
            per_layer = [
                {
                    "layer": layer,
                    "sequence_len": int(sequence_len),
                    "sequence_len_squared": int(sequence_len) ** 2,
                    "k_keep": int(sequence_len),
                    "k_keep_squared": int(sequence_len) ** 2,
                }
                for layer in self.sparse_layers
            ]
            return {
                "mode": (
                    "full_attention"
                    if self.full_attention_baseline
                    else "dense"
                ),
                "tau": self.tau,
                "sparse_layers": list(self.sparse_layers),
                "measured_from_runtime": False,
                "per_layer": per_layer,
                "sum_sequence_len_squared": sum(
                    record["sequence_len_squared"] for record in per_layer
                ),
                "sum_k_keep_squared": sum(
                    record["k_keep_squared"] for record in per_layer
                ),
            }

        request_id = str(request_id)
        deadline = time.monotonic() + 2.0
        records_by_layer = {}
        while True:
            self._read_new_records()
            records_by_layer = {
                int(record["layer"]): record
                for record in self.pending.get(request_id, [])
                if int(record["layer"]) in self.sparse_layers
            }
            missing_layers = [
                layer for layer in self.sparse_layers if layer not in records_by_layer
            ]
            if not missing_layers or time.monotonic() >= deadline:
                break
            time.sleep(0.05)

        if missing_layers:
            raise RuntimeError(
                f"request {request_id} is missing sparse k_keep statistics for "
                f"layers {missing_layers}; found {sorted(records_by_layer)} in {self.path}"
            )
        self.pending.pop(request_id, None)
        per_layer = [
            {
                "layer": layer,
                "sequence_len": int(records_by_layer[layer]["sequence_len"]),
                "sequence_len_squared": int(
                    records_by_layer[layer]["sequence_len"]
                )
                ** 2,
                "k_keep": int(records_by_layer[layer]["k_keep"]),
                "k_keep_squared": int(records_by_layer[layer]["k_keep_squared"]),
            }
            for layer in self.sparse_layers
        ]
        return {
            "mode": "sparse",
            "tau": self.tau,
            "sparse_layers": list(self.sparse_layers),
            "measured_from_runtime": True,
            "per_layer": per_layer,
            "sum_sequence_len_squared": sum(
                record["sequence_len_squared"] for record in per_layer
            ),
            "sum_k_keep_squared": sum(
                record["k_keep_squared"] for record in per_layer
            ),
        }


def generate_with_prefill_timing(model, model_input_ids, sampling_params):
    start = time.perf_counter()
    stream = model.generate(
        input_ids=model_input_ids,
        sampling_params=sampling_params,
        stream=True,
    )
    prefill_seconds = None
    result = None
    for chunk in stream:
        if prefill_seconds is None:
            prefill_seconds = time.perf_counter() - start
        result = chunk
    generation_seconds = time.perf_counter() - start
    if result is None or prefill_seconds is None:
        raise RuntimeError("generation stream ended before returning the first token")
    return result, prefill_seconds, generation_seconds


def prepare_model_input(tokenizer, prompt, max_length):
    """Reproduce eval/ruler/evaluate.py's exact prompt-to-ID pipeline."""
    tokenized_prompt = tokenizer(
        prompt,
        truncation=False,
        return_tensors="pt",
        add_special_tokens=True,
    ).input_ids[0]
    truncated = len(tokenized_prompt) > max_length
    if truncated:
        half = int(max_length / 2)
        prompt = tokenizer.decode(
            tokenized_prompt[:half], skip_special_tokens=True
        ) + tokenizer.decode(tokenized_prompt[-half:], skip_special_tokens=True)

    # The reference evaluator tokenizes a second time even when no truncation
    # occurred. Pass these IDs directly so SGLang cannot tokenize differently.
    model_input_ids = tokenizer(
        prompt,
        truncation=False,
        return_tensors="pt",
        add_special_tokens=True,
    ).input_ids[0]
    return prompt, model_input_ids.tolist(), len(model_input_ids), truncated


def ensure_dataset(args):
    dataset_root = Path(os.environ["RULER_DATA_ROOT"])
    missing = []
    for context_length in args.ruler_lengths:
        for task in args.tasks:
            data_path = dataset_root / str(context_length) / task / "validation.jsonl"
            if not data_path.exists():
                missing.append(data_path)

    if not missing:
        print(f"RULER data found: {dataset_root}")
        return dataset_root

    preview = "\n".join(str(path) for path in missing[:5])
    raise FileNotFoundError(f"Missing RULER validation files:\n{preview}")


def generate_task(model, tokenizer, data_path, out_path, max_new_tokens, max_length, args):
    data = read_jsonl(data_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    start_idx = 0
    if args.resume:
        start_idx = count_jsonl(out_path)
        if start_idx >= len(data):
            print(f"Skip existing complete file: {out_path}")
            return
    elif out_path.exists():
        out_path.unlink()

    if args.max_samples is not None:
        data = data[: args.max_samples]
        start_idx = min(start_idx, len(data))

    effective_max_new_tokens = (
        args.override_max_new_tokens
        if args.override_max_new_tokens is not None
        else max_new_tokens
    )
    sampling_params = {
        "temperature": 0,
        "top_p": 1.0,
        "min_new_tokens": 1,
        "max_new_tokens": effective_max_new_tokens,
    }

    with open(out_path, "a", encoding="utf-8") as f:
        iterator = tqdm(data[start_idx:], desc=f"{data_path.parent.name}@{data_path.parents[1].name}")
        for offset, example in enumerate(iterator, start=start_idx):
            prompt, model_input_ids, prompt_tokens, truncated = prepare_model_input(
                tokenizer, example["input"], max_length
            )
            result, prefill_seconds, generation_seconds = generate_with_prefill_timing(
                model, model_input_ids, sampling_params
            )
            model.flush_cache()
            request_id = result.get("meta_info", {}).get("id")
            sparse_kkeep = args.sparse_stats_reader.consume(
                request_id,
                prompt_tokens,
            )
            print(
                "[ruler_sparse_kkeep] "
                + json.dumps(
                    {
                        "request_id": request_id,
                        "sample_index": example.get("index", offset),
                        **sparse_kkeep,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                flush=True,
            )
            print(
                "[ruler_prefill] "
                + json.dumps(
                    {
                        "request_id": request_id,
                        "sample_index": example.get("index", offset),
                        "prompt_tokens": prompt_tokens,
                        "prefill_seconds": prefill_seconds,
                        "generation_seconds": generation_seconds,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                flush=True,
            )

            prediction = {
                "pred": result["text"],
                "answers": example["outputs"],
                "input": example["input"],
                "length": example.get("length"),
                "index": example.get("index", offset),
                "prompt_tokens": prompt_tokens,
                "truncated": truncated,
                "prefill_seconds": prefill_seconds,
                "generation_seconds": generation_seconds,
                "attention_stats": sparse_kkeep,
                "sparse_kkeep": sparse_kkeep,
            }
            json.dump(prediction, f, ensure_ascii=False)
            f.write("\n")
            f.flush()


def score_predictions(save_dir, selected_lengths, selected_tasks):
    all_scores = {}
    for context_length in selected_lengths:
        context_dir = save_dir / str(context_length)
        if not context_dir.is_dir():
            continue

        scores = {}
        for task in selected_tasks:
            task_file = context_dir / f"{task}.jsonl"
            if not task_file.exists():
                continue

            predictions, answers = [], []
            with open(task_file, "r", encoding="utf-8") as f:
                for line in tqdm(f, desc=f"Scoring {context_length}-{task}"):
                    data = json.loads(line)
                    predictions.append(postprocess_pred(data["pred"]))
                    answers.append(data["answers"])

            scores[task] = DATASET_TO_METRIC[task](predictions, answers)

        if scores:
            scores["average"] = f"{sum(scores.values()) / len(scores):.2f}"
            all_scores[str(context_length)] = scores["average"]

        with open(context_dir / "results.json", "w", encoding="utf-8") as f:
            json.dump(scores, f, ensure_ascii=False, indent=4)

    if all_scores:
        csv_path = save_dir / "results.csv"
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Context Length"] + [str(x) for x in selected_lengths])
            writer.writerow(["Results"] + [all_scores.get(str(x), "") for x in selected_lengths])


def evaluate(model, tokenizer, args):
    dataset_root = ensure_dataset(args)
    save_dir = Path(args.save_dir) / "ruler_onelaygain"
    save_dir.mkdir(parents=True, exist_ok=True)

    max_length = args.max_length or MODEL_TO_MAX_LENGTH.get(args.modelname, 131072)
    total_start = time.time()

    for context_length in args.ruler_lengths:
        length_dir = save_dir / str(context_length)
        length_dir.mkdir(parents=True, exist_ok=True)
        for task in args.tasks:
            data_path = dataset_root / str(context_length) / task / "validation.jsonl"
            out_path = length_dir / f"{task}.jsonl"
            max_new_tokens = TASK_TO_MAX_NEW_TOKENS[task]
            print(f"Generating RULER: length={context_length}, task={task}, max_new_tokens={max_new_tokens}")
            generate_task(
                model=model,
                tokenizer=tokenizer,
                data_path=data_path,
                out_path=out_path,
                max_new_tokens=max_new_tokens,
                max_length=max_length,
                args=args,
            )

        print(f"Scoring generated files under {length_dir}")
        if args.skip_score:
            print("Skip scoring because --skip_score is set")
        else:
            score_predictions(save_dir, args.ruler_lengths, args.tasks)

    print(f"RULER evaluation finished in {(time.time() - total_start) / 60:.2f} min")
    print(f"Predictions and scores saved to {save_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate RULER with customized sglang Engine.")
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
    )
    parser.add_argument("--modelname", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--save_dir", type=str, default="predgain")
    parser.add_argument("--ruler_lengths", type=int, nargs="+", default=[16384])
    parser.add_argument("--tasks", type=str, nargs="+", default=TASKS, choices=TASKS)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--override_max_new_tokens", type=int, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--resume", dest="resume", default=True, action="store_true")
    parser.add_argument("--no_resume", dest="resume", action="store_false")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base_gpu_id", type=int, default=0)
    parser.add_argument("--mem_fraction_static", type=float, default=0.792)
    parser.add_argument("--chunked_prefill_size", type=int, default=-1)
    parser.add_argument(
        "--sparse_tau",
        type=float,
        default=float(os.environ.get("SPARSE_INDEXER_TAU", "7.0")),
    )
    parser.add_argument(
        "--sparse_layers",
        type=int,
        nargs="+",
        default=list(range(15, 31)),
    )
    parser.add_argument(
        "--sparse_stats_file",
        type=str,
        default=os.environ.get("SPARSE_INDEXER_STATS_FILE"),
    )
    parser.add_argument(
        "--full_attention_baseline",
        action="store_true",
        help=(
            "Run standard full attention and bypass sparse indexer, RAT, and "
            "GQA gain paths."
        ),
    )
    parser.add_argument("--skip_score", action="store_true")
    args = parser.parse_args()

    return args


def main():
    args = parse_args()
    if args.chunked_prefill_size != -1:
        raise SystemExit("--chunked_prefill_size must be -1 for this evaluation")
    if not math.isfinite(args.sparse_tau):
        raise SystemExit("--sparse_tau must be finite")
    if not args.sparse_layers or len(set(args.sparse_layers)) != len(
        args.sparse_layers
    ):
        raise SystemExit("--sparse_layers must contain one or more unique layer ids")
    if args.full_attention_baseline:
        args.sparse_tau = 0.0
        args.sparse_stats_file = None
        for name in list(os.environ):
            if name.startswith(
                ("SPARSE_RAT_", "SPARSE_INDEXER_", "SPARSE_O_PROJ_")
            ):
                os.environ.pop(name, None)
        os.environ["SPARSE_FULL_ATTENTION_BASELINE"] = "1"
        os.environ["SPARSE_O_PROJ_FAST_GQA_GAIN"] = "0"
        os.environ["FUSEKERNELFAST"] = "0"
        os.environ["fusekernelfast"] = "0"
    else:
        os.environ["SPARSE_FULL_ATTENTION_BASELINE"] = "0"
    os.environ["SPARSE_INDEXER_TAU"] = repr(args.sparse_tau)
    os.environ["SPARSE_INDEXER_LAYERS"] = ",".join(
        str(layer) for layer in args.sparse_layers
    )
    if args.sparse_stats_file is not None:
        os.environ["SPARSE_INDEXER_STATS_FILE"] = args.sparse_stats_file
    args.sparse_stats_reader = SparseKKeepStatsReader(
        args.sparse_stats_file,
        args.sparse_tau,
        args.sparse_layers,
        full_attention_baseline=args.full_attention_baseline,
    )
    seed_everything(args.seed)
    ensure_dataset(args)
    model = None
    try:
        model, tokenizer = load_model_and_tokenizer(args)
        evaluate(model, tokenizer, args)
    finally:
        if model is not None and hasattr(model, "shutdown"):
            model.shutdown()


if __name__ == "__main__":
    main()
