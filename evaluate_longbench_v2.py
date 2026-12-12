import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional


SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
DEFAULT_CUDA_HOME = Path(
    os.environ.get("CUDA_HOME", "/usr/local/cuda")
).expanduser().resolve()
DEFAULT_MODEL = (
    SCRIPT_DIR
    / "models"
    / "0e9e39f249a16976918f6564b8830bc894c89659"
)
if not DEFAULT_MODEL.is_dir():
    DEFAULT_MODEL = (
        Path.home()
        / "model"
        / "models--meta-llama--Llama-3.1-8B-Instruct"
        / "snapshots"
        / "0e9e39f249a16976918f6564b8830bc894c89659"
    )
# Edit this list to run all desired sparse thresholds with one command.
SPARSE_INDEXER_TAU_LIST = [0.15, 0.2]
DEFAULT_COEFF_FILE_TEMPLATE = os.environ.get(
    "GQA_GAIN_COEFF_FILE_TEMPLATE",
    str(
        SCRIPT_DIR
        / "checkpoints" / "gain_tau{tau}.json"
    ),
)
DEFAULT_SAVE_ROOT = SCRIPT_DIR / "combined_multi_tau_longbench_v2_scores"
DEFAULT_SPARSE_LAYERS = tuple(range(15, 31))
FULL_ATTENTION_MODE = "full_attention"
METHOD_MODES = ("per_layer",)
ALL_MODES = (FULL_ATTENTION_MODE, *METHOD_MODES)
RUNTIME_GPU_ID = 0

# Official THUDM/LongBench-v2 zero-shot prompt (prompts/0shot.txt).
ZERO_SHOT_PROMPT = """Please read the following text and answer the question below.

<text>
$DOC$
</text>

What is the correct answer to this question: $Q$
Choices:
(A) $C_A$
(B) $C_B$
(C) $C_C$
(D) $C_D$

Format your response as follows: "The correct answer is (insert answer here)"."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run standalone LongBench-v2 zero-shot evaluation with dynamic "
            "sparse RAT/GQA gain or a true full-attention baseline."
        )
    )
    parser.add_argument(
        "--data_path",
        type=Path,
        required=True,
        help="Path to the local LongBench-v2 data.json or JSONL file.",
    )
    parser.add_argument("--save_root", type=Path, default=DEFAULT_SAVE_ROOT)
    parser.add_argument(
        "--modes",
        "--gain_modes",
        dest="modes",
        nargs="+",
        choices=ALL_MODES,
        default=["per_layer"],
    )
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL))
    parser.add_argument(
        "--max_model_len",
        type=int,
        default=None,
        help=(
            "Model context length. By default it is read from model config; "
            "max_new_tokens are reserved from this limit."
        ),
    )
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base_gpu_id", type=int, default=0)
    parser.add_argument("--mem_fraction_static", type=float, default=0.792)
    parser.add_argument("--chunked_prefill_size", type=int, default=-1)
    parser.add_argument(
        "--taus",
        "--tau",
        dest="taus",
        type=float,
        nargs="+",
        default=list(SPARSE_INDEXER_TAU_LIST),
        help=(
            "Sparse thresholds to run. Defaults to SPARSE_INDEXER_TAU_LIST "
            "defined at the top of this script."
        ),
    )
    parser.add_argument(
        "--sparse_layers",
        type=int,
        nargs="+",
        default=list(DEFAULT_SPARSE_LAYERS),
    )
    parser.add_argument(
        "--coeff_file_template",
        type=str,
        default=DEFAULT_COEFF_FILE_TEMPLATE,
        help=(
            "Coefficient path template; {tau} is replaced by each threshold."
        ),
    )
    parser.add_argument(
        "--coeff_file",
        type=Path,
        default=None,
        help="Backward-compatible fixed coefficient file for a single tau.",
    )
    parser.add_argument("--cpu_tree_threads", type=int, default=4)
    parser.add_argument(
        "--fuse_kernel_fast",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--domains", nargs="+", default=None)
    parser.add_argument("--difficulties", nargs="+", default=None)
    parser.add_argument("--lengths", nargs="+", default=None)
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument(
        "--_worker_mode",
        choices=ALL_MODES,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--_worker_tau",
        type=float,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    args.data_path = args.data_path.expanduser().resolve()
    args.save_root = args.save_root.expanduser().resolve()
    args.python = args.python.expanduser().resolve()
    if not args.data_path.is_file():
        raise SystemExit(f"LongBench-v2 data file does not exist: {args.data_path}")
    if not args.python.is_file():
        raise SystemExit(f"Python executable does not exist: {args.python}")
    if args.base_gpu_id < 0:
        raise SystemExit("--base_gpu_id must be non-negative")
    if not 0.0 < args.mem_fraction_static < 1.0:
        raise SystemExit("--mem_fraction_static must be between 0 and 1")
    if args.chunked_prefill_size != -1:
        raise SystemExit("--chunked_prefill_size must be -1 for this evaluation")
    if not args.taus:
        raise SystemExit("--taus must contain at least one value")
    if any(not math.isfinite(tau) for tau in args.taus):
        raise SystemExit("all --taus values must be finite")
    if len(set(args.taus)) != len(args.taus):
        raise SystemExit("--taus cannot contain duplicate values")
    if len(args.sparse_layers) != 16 or len(set(args.sparse_layers)) != 16:
        raise SystemExit("--sparse_layers must contain exactly 16 unique layers")
    if any(layer < 0 for layer in args.sparse_layers):
        raise SystemExit("--sparse_layers cannot contain negative layers")
    if args.max_model_len is not None and args.max_model_len <= 0:
        raise SystemExit("--max_model_len must be positive")
    if args.max_new_tokens <= 0:
        raise SystemExit("--max_new_tokens must be positive")
    if args.max_samples is not None and args.max_samples < 0:
        raise SystemExit("--max_samples cannot be negative")
    method_modes = [mode for mode in args.modes if mode in METHOD_MODES]
    if method_modes and any(tau <= 0.0 for tau in args.taus):
        raise SystemExit("sparse method modes require all --taus values to be > 0")
    if args.coeff_file is not None and len(args.taus) != 1:
        raise SystemExit("--coeff_file can only be used with exactly one tau")


def validate_coeff_file(path: Path, modes: Iterable[str]) -> Path:
    path = path.expanduser().resolve()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit(f"failed to read coefficient file {path}: {exc}") from exc
    if payload.get("model_type") != "balanced_regression_tree":
        raise SystemExit(f"coefficient file is not a balanced tree: {path}")
    for mode in modes:
        selected = (
            next(iter((payload.get("layers") or {}).values()), None)
        )
        if not isinstance(selected, dict) or selected.get("model_type") != (
            "balanced_regression_tree"
        ):
            raise SystemExit(f"coefficient file has no usable {mode} tree")
    return path


def tau_label(tau: float) -> str:
    return format(float(tau), ".15g")


def resolve_coeff_file(args: argparse.Namespace, tau: float) -> Path:
    if args.coeff_file is not None:
        return args.coeff_file.expanduser().resolve()
    try:
        rendered = args.coeff_file_template.format(tau=tau_label(tau))
    except (KeyError, ValueError) as exc:
        raise SystemExit(
            "--coeff_file_template must contain a valid {tau} placeholder"
        ) from exc
    return Path(rendered).expanduser().resolve()


def run_directory(
    save_root: Path, mode: str, tau: Optional[float]
) -> Path:
    if mode == FULL_ATTENTION_MODE:
        return save_root / FULL_ATTENTION_MODE
    if tau is None:
        raise ValueError(f"mode {mode} requires a tau")
    return save_root / f"tau_{tau_label(tau)}" / mode


def mode_environment(
    args: argparse.Namespace,
    mode: str,
    tau: Optional[float],
    stats_file: Path,
    coeff_file: Optional[Path],
) -> Dict[str, str]:
    env = os.environ.copy()
    for name in list(env):
        if name.startswith(
            ("SPARSE_RAT_", "SPARSE_INDEXER_", "SPARSE_O_PROJ_")
        ):
            env.pop(name, None)
    for name in (
        "SPARSE_FULL_ATTENTION_BASELINE",
        "FUSEKERNELFAST",
        "fusekernelfast",
    ):
        env.pop(name, None)

    env_prefix = args.python.parent.parent
    path_entries = [str(DEFAULT_CUDA_HOME / "bin"), str(env_prefix / "bin")]
    if env.get("PATH"):
        path_entries.append(env["PATH"])
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": str(args.base_gpu_id),
            "CUDA_HOME": str(DEFAULT_CUDA_HOME),
            "NVCC": str(DEFAULT_CUDA_HOME / "bin" / "nvcc"),
            "CONDA_PREFIX": str(env_prefix),
            "PATH": os.pathsep.join(path_entries),
            "PYTHONUNBUFFERED": "1",
        }
    )

    layers = ",".join(str(layer) for layer in args.sparse_layers)
    if mode == FULL_ATTENTION_MODE:
        env.update(
            {
                "SPARSE_FULL_ATTENTION_BASELINE": "1",
                "SPARSE_INDEXER_TAU": "0.0",
                "SPARSE_INDEXER_LAYERS": layers,
                "SPARSE_O_PROJ_FAST_GQA_GAIN": "0",
                "FUSEKERNELFAST": "0",
                "fusekernelfast": "0",
            }
        )
        return env

    if tau is None:
        raise ValueError(f"mode {mode} requires a tau")

    env.update(
        {
            "SPARSE_FULL_ATTENTION_BASELINE": "0",
            "SPARSE_INDEXER_TAU": repr(tau),
            "SPARSE_INDEXER_LAYERS": layers,
            "SPARSE_INDEXER_STATS_FILE": str(stats_file),
            "SPARSE_O_PROJ_FAST_GQA_GAIN": "1",
            "SPARSE_O_PROJ_GQA_GAIN_COEFF_MODE": mode,
            "SPARSE_O_PROJ_GQA_GAIN_CPU_TREE_THREADS": str(
                max(1, args.cpu_tree_threads)
            ),
            "FUSEKERNELFAST": "1" if args.fuse_kernel_fast else "0",
            "fusekernelfast": "1" if args.fuse_kernel_fast else "0",
        }
    )
    if coeff_file is not None:
        env["SPARSE_O_PROJ_GQA_GAIN_COEFF_FILE"] = str(coeff_file)
    return env


def driver(args: argparse.Namespace) -> None:
    method_modes = [mode for mode in args.modes if mode in METHOD_MODES]
    coeff_files: Dict[str, Path] = {}
    if method_modes:
        for tau in args.taus:
            label = tau_label(tau)
            coeff_files[label] = validate_coeff_file(
                resolve_coeff_file(args, tau), method_modes
            )

    args.save_root.mkdir(parents=True, exist_ok=True)
    config = {
        "data_path": str(args.data_path),
        "model": args.model,
        "modes": args.modes,
        "max_model_len": args.max_model_len,
        "max_new_tokens": args.max_new_tokens,
        "max_samples": args.max_samples,
        "taus": args.taus,
        "sparse_layers": args.sparse_layers,
        "coeff_file_template": args.coeff_file_template,
        "coeff_files": {
            label: str(path) for label, path in coeff_files.items()
        },
        "base_gpu_id": args.base_gpu_id,
        "runtime_gpu_id": RUNTIME_GPU_ID,
        "mem_fraction_static": args.mem_fraction_static,
        "chunked_prefill_size": args.chunked_prefill_size,
        "zero_shot_prompt_embedded": True,
        "single_tokenization_then_token_id_truncation": True,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(args.save_root / "eval_config.json", config)

    runs: List[tuple[str, Optional[float]]] = []
    if FULL_ATTENTION_MODE in args.modes:
        runs.append((FULL_ATTENTION_MODE, None))
    for tau in args.taus:
        for mode in args.modes:
            if mode in METHOD_MODES:
                runs.append((mode, tau))

    base_argv = list(sys.argv[1:])
    for mode, tau in runs:
        mode_dir = run_directory(args.save_root, mode, tau)
        mode_dir.mkdir(parents=True, exist_ok=True)
        stats_file = mode_dir / "sparse_sequence_runtime.jsonl"
        stats_file.unlink(missing_ok=True)
        cmd = [
            str(args.python),
            str(SCRIPT_PATH),
            *base_argv,
            "--_worker_mode",
            mode,
        ]
        if tau is not None:
            cmd.extend(["--_worker_tau", tau_label(tau)])
        coeff_file = (
            None
            if tau is None
            else coeff_files.get(tau_label(tau))
        )
        env = mode_environment(
            args, mode, tau, stats_file, coeff_file
        )
        print(
            f"[longbench_v2_driver] mode={mode} "
            f"tau={'none' if tau is None else tau_label(tau)} "
            f"coeff_file={coeff_file} save_dir={mode_dir} "
            f"physical_gpu={args.base_gpu_id}",
            flush=True,
        )
        print("[longbench_v2_cmd] " + " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=SCRIPT_DIR, env=env, check=True)

    combined: Dict[str, object] = {"taus": {}}
    for mode, tau in runs:
        summary_path = run_directory(
            args.save_root, mode, tau
        ) / "summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if mode == FULL_ATTENTION_MODE:
                combined[FULL_ATTENTION_MODE] = summary
            else:
                label = tau_label(tau)
                tau_summaries = combined["taus"].setdefault(label, {})
                tau_summaries[mode] = summary
    write_json(args.save_root / "score_summary.json", combined)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)


def read_dataset(path: Path) -> List[dict]:
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            data = [json.loads(line) for line in f if line.strip()]
    else:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    if isinstance(data, dict):
        data = data.get("data", data.get("train", data.get("examples")))
    if not isinstance(data, list):
        raise ValueError("LongBench-v2 data must be a JSON list or a data list")
    return [normalize_sample(item, index) for index, item in enumerate(data)]


def normalize_sample(sample: object, index: int) -> dict:
    if not isinstance(sample, dict):
        raise ValueError(f"sample {index} is not a JSON object")
    normalized = dict(sample)
    if "choices" in normalized:
        choices = normalized["choices"]
        if not isinstance(choices, list) or len(choices) < 4:
            raise ValueError(f"sample {index} has fewer than four choices")
        for letter, choice in zip("ABCD", choices):
            normalized.setdefault(f"choice_{letter}", choice)
    for letter in "ABCD":
        if f"choice_{letter}" not in normalized and letter in normalized:
            normalized[f"choice_{letter}"] = normalized[letter]
    required = [
        "context",
        "question",
        "choice_A",
        "choice_B",
        "choice_C",
        "choice_D",
        "answer",
    ]
    missing = [name for name in required if name not in normalized]
    if missing:
        raise ValueError(f"sample {index} is missing fields: {missing}")
    normalized.setdefault("_id", str(index))
    answer = normalized["answer"]
    if isinstance(answer, int) and 0 <= answer < 4:
        answer = "ABCD"[answer]
    normalized["answer"] = str(answer).strip().upper()
    return normalized


def filter_samples(samples: List[dict], args: argparse.Namespace) -> List[dict]:
    domains = None if args.domains is None else set(args.domains)
    difficulties = (
        None if args.difficulties is None else set(args.difficulties)
    )
    lengths = None if args.lengths is None else set(args.lengths)
    selected = [
        sample
        for sample in samples
        if (domains is None or sample.get("domain") in domains)
        and (
            difficulties is None
            or sample.get("difficulty") in difficulties
        )
        and (lengths is None or sample.get("length") in lengths)
    ]
    if args.max_samples is not None:
        selected = selected[: args.max_samples]
    return selected


def format_zero_shot_prompt(sample: dict) -> str:
    replacements = {
        "$DOC$": str(sample["context"]).strip(),
        "$Q$": str(sample["question"]).strip(),
        "$C_A$": str(sample["choice_A"]).strip(),
        "$C_B$": str(sample["choice_B"]).strip(),
        "$C_C$": str(sample["choice_C"]).strip(),
        "$C_D$": str(sample["choice_D"]).strip(),
    }
    prompt = ZERO_SHOT_PROMPT
    for marker, value in replacements.items():
        prompt = prompt.replace(marker, value)
    return prompt


def infer_model_context_length(model_path: str, tokenizer) -> int:
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    candidates = []
    for name in (
        "max_position_embeddings",
        "model_max_length",
        "seq_length",
        "n_positions",
    ):
        value = getattr(config, name, None)
        if isinstance(value, int) and 0 < value < 10_000_000:
            candidates.append(value)
    tokenizer_limit = getattr(tokenizer, "model_max_length", None)
    if (
        isinstance(tokenizer_limit, int)
        and 0 < tokenizer_limit < 10_000_000
    ):
        candidates.append(tokenizer_limit)
    if not candidates:
        raise ValueError(
            "cannot infer model context length; pass --max_model_len explicitly"
        )
    return max(candidates)


def prepare_input_ids(
    tokenizer,
    sample: dict,
    max_model_len: int,
    max_new_tokens: int,
) -> tuple[List[int], int, bool]:
    max_input_tokens = max_model_len - max_new_tokens
    if max_input_tokens <= 0:
        raise ValueError("max_model_len must exceed max_new_tokens")
    prompt = format_zero_shot_prompt(sample)
    messages = [{"role": "user", "content": prompt}]
    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )
    if hasattr(input_ids, "tolist"):
        input_ids = input_ids.tolist()
    if input_ids and isinstance(input_ids[0], list):
        if len(input_ids) != 1:
            raise ValueError("chat template returned an unexpected batch")
        input_ids = input_ids[0]
    input_ids = [int(token_id) for token_id in input_ids]
    original_tokens = len(input_ids)
    truncated = original_tokens > max_input_tokens
    if truncated:
        head_tokens = max_input_tokens // 2
        tail_tokens = max_input_tokens - head_tokens
        input_ids = input_ids[:head_tokens] + input_ids[-tail_tokens:]
    return input_ids, original_tokens, truncated


def extract_answer(response: str) -> Optional[str]:
    response = response.replace("*", "")
    match = re.search(r"The correct answer is \(([A-D])\)", response)
    if match:
        return match.group(1)
    match = re.search(r"The correct answer is ([A-D])", response)
    return None if match is None else match.group(1)


class SequenceStatsReader:
    def __init__(
        self,
        path: Optional[Path],
        tau: float,
        sparse_layers: Iterable[int],
        full_attention: bool,
    ):
        self.path = path
        self.tau = float(tau)
        self.sparse_layers = tuple(int(layer) for layer in sparse_layers)
        self.full_attention = bool(full_attention)
        self.offset = 0
        self.pending: Dict[str, List[dict]] = {}

    def _read_new_records(self) -> None:
        if self.path is None or not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as f:
            f.seek(self.offset)
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    request_id = str(record.get("request_id"))
                    self.pending.setdefault(request_id, []).append(record)
            self.offset = f.tell()

    def consume(self, request_id: object, prompt_tokens: int) -> dict:
        records_by_layer: Dict[int, dict] = {}
        if not self.full_attention and self.tau > 0.0:
            key = str(request_id)
            deadline = time.monotonic() + 2.0
            while True:
                self._read_new_records()
                records_by_layer = {
                    int(record["layer"]): record
                    for record in self.pending.get(key, [])
                    if int(record["layer"]) in self.sparse_layers
                }
                if len(records_by_layer) == len(self.sparse_layers):
                    break
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.05)
            self.pending.pop(key, None)

        per_layer = []
        for layer in self.sparse_layers:
            runtime = records_by_layer.get(layer)
            total_len = (
                prompt_tokens
                if runtime is None
                else int(runtime["sequence_len"])
            )
            selected_len = (
                total_len if runtime is None else int(runtime["k_keep"])
            )
            per_layer.append(
                {
                    "layer": layer,
                    "total_seq_len": total_len,
                    "selected_seq_len": selected_len,
                    "total_sequence_len": total_len,
                    "selected_sequence_len": selected_len,
                    "total_seq_len_squared": total_len**2,
                    "selected_seq_len_squared": selected_len**2,
                    "total_sequence_len_squared": total_len**2,
                    "selected_sequence_len_squared": selected_len**2,
                    "measured_from_runtime": runtime is not None,
                }
            )
        mode = (
            "full_attention"
            if self.full_attention
            else "dense" if self.tau <= 0.0
            else "sparse"
        )
        return {
            "mode": mode,
            "tau": 0.0 if self.full_attention else self.tau,
            "sparse_layers": list(self.sparse_layers),
            "per_layer": per_layer,
            "sum_total_sequence_len_squared": sum(
                row["total_sequence_len_squared"] for row in per_layer
            ),
            "sum_selected_sequence_len_squared": sum(
                row["selected_sequence_len_squared"] for row in per_layer
            ),
            "sum_total_seq_len_squared": sum(
                row["total_seq_len_squared"] for row in per_layer
            ),
            "sum_selected_seq_len_squared": sum(
                row["selected_seq_len_squared"] for row in per_layer
            ),
            "runtime_layers": sorted(records_by_layer),
            "fallback_full_attention_layers": [
                layer
                for layer in self.sparse_layers
                if layer not in records_by_layer
            ],
        }


def generate_streaming(model, input_ids: List[int], sampling_params: dict):
    start = time.perf_counter()
    stream = model.generate(
        input_ids=input_ids,
        sampling_params=sampling_params,
        stream=True,
    )
    prefill_seconds = None
    final_result = None
    for chunk in stream:
        if prefill_seconds is None:
            prefill_seconds = time.perf_counter() - start
        final_result = chunk
    generation_seconds = time.perf_counter() - start
    if final_result is None or prefill_seconds is None:
        raise RuntimeError("generation ended before the first streamed token")
    return final_result, prefill_seconds, generation_seconds


def load_completed_ids(path: Path) -> set[str]:
    completed = set()
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                completed.add(str(json.loads(line)["_id"]))
            except (json.JSONDecodeError, KeyError):
                continue
    return completed


def group_accuracy(rows: List[dict], field: str) -> dict:
    groups: Dict[str, List[bool]] = {}
    for row in rows:
        key = str(row.get(field, "unknown"))
        groups.setdefault(key, []).append(bool(row.get("judge")))
    return {
        key: {
            "correct": sum(values),
            "count": len(values),
            "accuracy": sum(values) / len(values),
        }
        for key, values in sorted(groups.items())
    }


def build_summary(
    rows: List[dict], mode: str, tau: Optional[float]
) -> dict:
    correct = sum(bool(row.get("judge")) for row in rows)
    return {
        "mode": mode,
        "tau": tau,
        "count": len(rows),
        "correct": correct,
        "accuracy": None if not rows else correct / len(rows),
        "difficulty": group_accuracy(rows, "difficulty"),
        "length": group_accuracy(rows, "length"),
        "domain": group_accuracy(rows, "domain"),
        "mean_prefill_seconds": (
            None
            if not rows
            else sum(float(row["prefill_seconds"]) for row in rows)
            / len(rows)
        ),
        "sum_total_sequence_len_squared": sum(
            int(row["attention_stats"]["sum_total_sequence_len_squared"])
            for row in rows
        ),
        "sum_selected_sequence_len_squared": sum(
            int(row["attention_stats"]["sum_selected_sequence_len_squared"])
            for row in rows
        ),
    }


def worker(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    from tqdm import tqdm
    from transformers import AutoTokenizer

    random.seed(args.seed)
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    worker_tau = (
        None
        if args._worker_mode == FULL_ATTENTION_MODE
        else args._worker_tau
    )
    if args._worker_mode != FULL_ATTENTION_MODE and worker_tau is None:
        raise ValueError("sparse worker mode requires --_worker_tau")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        use_fast=False,
        legacy=False,
        trust_remote_code=True,
    )
    if tokenizer.chat_template is None:
        raise ValueError(
            "the tokenizer has no chat template; a final one-pass chat encoding "
            "cannot be constructed safely"
        )
    max_model_len = args.max_model_len or infer_model_context_length(
        args.model, tokenizer
    )
    if max_model_len <= args.max_new_tokens:
        raise ValueError("max_model_len must exceed max_new_tokens")

    import sglang as sgl

    model = sgl.Engine(
        attention_backend="flashinfer",
        model_path=args.model,
        base_gpu_id=RUNTIME_GPU_ID,
        disable_cuda_graph=True,
        enable_torch_compile=False,
        mem_fraction_static=args.mem_fraction_static,
        disable_radix_cache=True,
        chunked_prefill_size=args.chunked_prefill_size,
        context_length=max_model_len,
    )
    mode_dir = run_directory(
        args.save_root, args._worker_mode, worker_tau
    )
    output_path = mode_dir / "predictions.jsonl"
    if args.no_resume:
        output_path.unlink(missing_ok=True)
    completed_ids = load_completed_ids(output_path)
    samples = filter_samples(read_dataset(args.data_path), args)
    pending = [
        sample for sample in samples if str(sample["_id"]) not in completed_ids
    ]
    stats_path = mode_dir / "sparse_sequence_runtime.jsonl"
    stats_reader = SequenceStatsReader(
        None if args._worker_mode == FULL_ATTENTION_MODE else stats_path,
        0.0 if args._worker_mode == FULL_ATTENTION_MODE else worker_tau,
        args.sparse_layers,
        args._worker_mode == FULL_ATTENTION_MODE,
    )
    sampling_params = {
        "temperature": 0.0,
        "top_p": 1.0,
        "min_new_tokens": 1,
        "max_new_tokens": args.max_new_tokens,
    }

    mode_dir.mkdir(parents=True, exist_ok=True)
    try:
        with output_path.open("a", encoding="utf-8") as output_file:
            for sample in tqdm(pending, desc=f"LongBench-v2 {args._worker_mode}"):
                input_ids, original_tokens, truncated = prepare_input_ids(
                    tokenizer,
                    sample,
                    max_model_len,
                    args.max_new_tokens,
                )
                result, prefill_seconds, generation_seconds = generate_streaming(
                    model, input_ids, sampling_params
                )
                model.flush_cache()
                response = str(result.get("text", "")).strip()
                prediction = extract_answer(response)
                request_id = result.get("meta_info", {}).get("id")
                attention_stats = stats_reader.consume(
                    request_id, len(input_ids)
                )
                row = {
                    "_id": sample["_id"],
                    "domain": sample.get("domain"),
                    "sub_domain": sample.get("sub_domain"),
                    "difficulty": sample.get("difficulty"),
                    "length": sample.get("length"),
                    "question": sample["question"],
                    "choice_A": sample["choice_A"],
                    "choice_B": sample["choice_B"],
                    "choice_C": sample["choice_C"],
                    "choice_D": sample["choice_D"],
                    "answer": sample["answer"],
                    "pred": prediction,
                    "judge": prediction == sample["answer"],
                    "response": response,
                    "request_id": request_id,
                    "tau": worker_tau,
                    "context_chars": len(str(sample["context"])),
                    "original_prompt_tokens": original_tokens,
                    "prompt_tokens": len(input_ids),
                    "max_model_len": max_model_len,
                    "max_new_tokens": args.max_new_tokens,
                    "truncated": truncated,
                    "truncation": (
                        "middle_token_id_slice" if truncated else None
                    ),
                    "prefill_seconds": prefill_seconds,
                    "generation_seconds": generation_seconds,
                    "attention_stats": attention_stats,
                }
                output_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                output_file.flush()
                print(
                    "[longbench_v2_sample] "
                    + json.dumps(
                        {
                            "mode": args._worker_mode,
                            "tau": worker_tau,
                            "_id": sample["_id"],
                            "prompt_tokens": len(input_ids),
                            "truncated": truncated,
                            "prefill_seconds": prefill_seconds,
                            "sum_total_sequence_len_squared": (
                                attention_stats[
                                    "sum_total_sequence_len_squared"
                                ]
                            ),
                            "sum_selected_sequence_len_squared": (
                                attention_stats[
                                    "sum_selected_sequence_len_squared"
                                ]
                            ),
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    flush=True,
                )
    finally:
        if hasattr(model, "shutdown"):
            model.shutdown()

    rows = []
    with output_path.open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    write_json(
        mode_dir / "summary.json",
        build_summary(rows, args._worker_mode, worker_tau),
    )


def main() -> None:
    args = parse_args()
    validate_args(args)
    if args._worker_mode is None:
        driver(args)
    else:
        worker(args)


if __name__ == "__main__":
    main()
