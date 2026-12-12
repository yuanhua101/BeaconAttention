#!/usr/bin/env python3
"""Collect dynamic-sparse GQA gain training dumps from LongBench.

The launcher prepares the longest N examples of every selected LongBench task,
then starts one fresh worker per target layer.  A worker exposes only its target
layer through SPARSE_INDEXER_LAYERS, so every preceding layer is dense and does
not run the Q/K scorer, sparse attention, o_proj gain, or index construction.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


SCRIPT_DIR = Path(__file__).resolve().parent
TS_ROOT = Path(os.environ.get("DYNAMIC_RAT_ROOT", SCRIPT_DIR)).expanduser().resolve()
TS_PYTHON = Path(sys.executable).resolve()
DEFAULT_OUT_ROOT = TS_ROOT / "runs/gain_dumps"
DEFAULT_LONG_SCRIPT = TS_ROOT / "configs" / "longbench_prompts.py"
DEFAULT_DATA_ROOT = Path(
    os.environ.get("LONGBENCH_DATA_ROOT", str(TS_ROOT / "data" / "longbench"))
).expanduser().resolve()
MODEL_SNAPSHOT = "0e9e39f249a16976918f6564b8830bc894c89659"
_MODEL_CANDIDATES = (
    TS_ROOT / "models" / MODEL_SNAPSHOT,
    Path.home()
    / "model"
    / "models--meta-llama--Llama-3.1-8B-Instruct"
    / "snapshots"
    / MODEL_SNAPSHOT,
)
DEFAULT_MODEL = os.environ.get(
    "MODEL_PATH",
    str(next((path for path in _MODEL_CANDIDATES if path.is_dir()), _MODEL_CANDIDATES[0])),
)
DEFAULT_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_MAX_LENGTH = 25 * 1024
DEFAULT_LAYERS = tuple(range(15, 31))
NO_CHAT_TASKS = frozenset(
    ("trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p")
)
COLLECTION_SCHEMA = "dynamic_sparse_gqa_gain_longbench"
COLLECTION_VERSION = 1


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_env_layers() -> List[int]:
    raw = os.environ.get(
        "SPARSE_INDEXER_LAYERS", ",".join(str(layer) for layer in DEFAULT_LAYERS)
    )
    try:
        layers = [int(value.strip()) for value in raw.split(",") if value.strip()]
    except ValueError as exc:
        raise SystemExit("SPARSE_INDEXER_LAYERS must contain comma-separated integers") from exc
    return list(dict.fromkeys(layers))


def env_tau() -> float:
    try:
        return float(os.environ.get("SPARSE_INDEXER_TAU", "0.15"))
    except ValueError as exc:
        raise SystemExit("SPARSE_INDEXER_TAU must be a floating-point number") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Collect dynamic-threshold sparse/dense o_proj training data from the "
            "longest LongBench examples, one isolated sparse layer at a time."
        )
    )
    parser.add_argument("--out_root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=None,
        help="Sparse layer ids. Default: SPARSE_INDEXER_LAYERS (15..30 if unset).",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=env_tau(),
        help="Dynamic discarded-mass threshold used while collecting. Default: SPARSE_INDEXER_TAU or 0.1.",
    )
    parser.add_argument("--tasks", type=str, nargs="+", default=None)
    parser.add_argument(
        "--max_samples",
        type=positive_int,
        default=2,
        help="Select the longest N examples independently for every LongBench task.",
    )
    parser.add_argument("--max_length", type=positive_int, default=16*1024)
    parser.add_argument("--collect_max_new_tokens", type=positive_int, default=1)
    parser.add_argument("--base_gpu_id", type=int, default=0)
    parser.add_argument("--mem_fraction_static", type=float, default=0.792)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--modelname", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--python", type=Path, default=TS_PYTHON)
    parser.add_argument("--longbench_script", type=Path, default=DEFAULT_LONG_SCRIPT)
    parser.add_argument("--longbench_data_root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--rebuild_prepared_data", action="store_true")
    parser.add_argument("--prepare_only", action="store_true")
    parser.add_argument("--no_build_layer_file", action="store_true")
    parser.add_argument("--rebuild_layer_file", action="store_true")
    parser.add_argument("--no_exit_after_dump", action="store_true")

    # Internal worker arguments.  The parent always supplies these in a fresh process.
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker_layer", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--prepared_data", type=Path, default=None, help=argparse.SUPPRESS)
    return parser.parse_args()


def literal_assignments(path: Path, names: Iterable[str]) -> Dict[str, object]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError) as exc:
        raise RuntimeError(f"cannot read LongBench definitions from {path}: {exc}") from exc
    wanted = set(names)
    found: Dict[str, object] = {}
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name) and target.id in wanted:
                try:
                    found[target.id] = safe_literal(node.value)
                except (ValueError, TypeError, SyntaxError) as exc:
                    raise RuntimeError(
                        f"{target.id} in {path} must contain only literals and integer arithmetic"
                    ) from exc
    missing = wanted.difference(found)
    if missing:
        raise RuntimeError(f"missing {', '.join(sorted(missing))} in {path}")
    return found


def safe_literal(node: ast.AST):
    """Evaluate literals plus the small integer expressions used by long.py."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Dict):
        return {
            safe_literal(key): safe_literal(value)
            for key, value in zip(node.keys, node.values)
        }
    if isinstance(node, (ast.List, ast.Tuple)):
        values = [safe_literal(value) for value in node.elts]
        return tuple(values) if isinstance(node, ast.Tuple) else values
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = safe_literal(node.operand)
        if not isinstance(value, (int, float)):
            raise TypeError("unary arithmetic requires a number")
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv)
    ):
        left = safe_literal(node.left)
        right = safe_literal(node.right)
        if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
            raise TypeError("binary arithmetic requires numbers")
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        return left // right
    raise ValueError(f"unsupported expression: {ast.dump(node, include_attributes=False)}")


def load_longbench_definitions(path: Path) -> Tuple[Dict[str, str], Dict[str, int], Dict[str, int]]:
    values = literal_assignments(path, ("dataset2prompt", "dataset2maxlen", "model2maxlen"))
    prompts = {str(key): str(value) for key, value in dict(values["dataset2prompt"]).items()}
    generation_lengths = {
        str(key): int(value) for key, value in dict(values["dataset2maxlen"]).items()
    }
    model_lengths = {str(key): int(value) for key, value in dict(values["model2maxlen"]).items()}
    if prompts.keys() != generation_lengths.keys():
        raise RuntimeError("dataset2prompt and dataset2maxlen task sets do not match")
    return prompts, generation_lengths, model_lengths


def configure_args(args: argparse.Namespace) -> Tuple[Dict[str, str], Dict[str, int]]:
    prompts, generation_lengths, model_lengths = load_longbench_definitions(
        args.longbench_script.expanduser().resolve()
    )
    args.out_root = args.out_root.expanduser().resolve()
    args.longbench_data_root = args.longbench_data_root.expanduser().resolve()
    args.longbench_script = args.longbench_script.expanduser().resolve()
    args.layers = list(dict.fromkeys(args.layers if args.layers is not None else parse_env_layers()))
    if not args.layers:
        raise SystemExit("at least one sparse layer is required")
    invalid_layers = [layer for layer in args.layers if layer < 0 or layer > 31]
    if invalid_layers:
        raise SystemExit(f"--layers must be in [0, 31]; invalid={invalid_layers}")
    if not math.isfinite(args.tau) or not 0.0 < args.tau <= 1.0:
        raise SystemExit("--tau must be finite and in (0, 1] for sparse dump collection")
    if args.max_length is None:
        args.max_length = model_lengths.get(args.modelname, DEFAULT_MAX_LENGTH)

    available = [
        task
        for task in prompts
        if (args.longbench_data_root / f"{task}.jsonl").is_file()
    ]
    missing_files = [
        task
        for task in prompts
        if not (args.longbench_data_root / f"{task}.jsonl").is_file()
    ]
    if missing_files:
        print(f"[longbench_missing_tasks] tasks={missing_files}", flush=True)
    args.tasks = list(dict.fromkeys(args.tasks if args.tasks is not None else available))
    unknown = [task for task in args.tasks if task not in prompts]
    missing = [
        task
        for task in args.tasks
        if not (args.longbench_data_root / f"{task}.jsonl").is_file()
    ]
    if unknown or missing:
        raise SystemExit(f"invalid LongBench tasks: unknown={unknown}, missing_files={missing}")
    if not args.tasks:
        raise SystemExit(f"no LongBench JSONL files found below {args.longbench_data_root}")
    return prompts, generation_lengths


def atomic_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"invalid JSON in {path}:{line_number}: {exc}") from exc


def encode_prompt(tokenizer, prompt: str, task: str) -> List[int]:
    if task in NO_CHAT_TASKS:
        encoded = tokenizer(prompt, truncation=False, add_special_tokens=True)["input_ids"]
    else:
        encoded = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )

    # Depending on the transformers/tokenizer version, tokenization may return
    # a plain list, a tensor, or a BatchEncoding-style mapping.
    if isinstance(encoded, dict) or hasattr(encoded, "keys"):
        try:
            encoded = encoded["input_ids"]
        except (KeyError, TypeError) as exc:
            keys = list(encoded.keys()) if hasattr(encoded, "keys") else []
            raise TypeError(
                f"tokenizer returned {type(encoded).__name__} without input_ids; keys={keys}"
            ) from exc
    elif hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if isinstance(encoded, tuple):
        encoded = list(encoded)
    if not isinstance(encoded, list):
        raise TypeError(
            f"tokenizer input_ids must be list-like, got {type(encoded).__name__}"
        )
    if encoded and isinstance(encoded[0], (list, tuple)):
        if len(encoded) != 1:
            raise ValueError(
                f"expected one encoded prompt, got a batch of {len(encoded)} prompts"
            )
        encoded = encoded[0]
    try:
        return [int(token_id) for token_id in encoded]
    except (TypeError, ValueError) as exc:
        first_type = type(encoded[0]).__name__ if encoded else "empty"
        raise TypeError(
            f"tokenizer input_ids must contain integers, first element type={first_type}"
        ) from exc


def middle_truncate(input_ids: Sequence[int], max_length: int) -> Tuple[List[int], bool]:
    values = list(input_ids)
    if len(values) <= max_length:
        return values, False
    left = max_length // 2
    right = max_length - left
    return values[:left] + values[-right:], True


def prepared_config(args: argparse.Namespace) -> Dict:
    return {
        "schema": "longbench_longest_n_tokenized",
        "version": 1,
        "longbench_script": str(args.longbench_script),
        "longbench_data_root": str(args.longbench_data_root),
        "tasks": args.tasks,
        "max_samples_per_task": int(args.max_samples),
        "model": str(Path(args.model).expanduser()),
        "modelname": args.modelname,
        "max_length": int(args.max_length),
        "selection": "descending_full_model_prompt_token_count",
        "truncation": "middle_after_longest_n_selection",
        "no_chat_tasks": sorted(NO_CHAT_TASKS),
    }


def prepare_longbench_data(args: argparse.Namespace, prompts: Dict[str, str]) -> Path:
    prepared_path = args.out_root / "longbench_longest_n.jsonl"
    config_path = args.out_root / "longbench_prepared_config.json"
    desired = prepared_config(args)
    if prepared_path.is_file() and config_path.is_file() and not args.rebuild_prepared_data:
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        comparable = {key: existing.get(key) for key in desired}
        if comparable != desired:
            mismatches = [key for key in desired if existing.get(key) != desired[key]]
            raise SystemExit(
                f"prepared LongBench data has incompatible settings {mismatches}; "
                "use --rebuild_prepared_data or a fresh --out_root"
            )
        print(f"[prepared_data_reuse] path={prepared_path}", flush=True)
        return prepared_path

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit("transformers is required to prepare LongBench prompts") from exc
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    selected_records: List[Dict] = []
    for task in args.tasks:
        data_path = args.longbench_data_root / f"{task}.jsonl"
        candidates = []
        for source_index, example in enumerate(iter_jsonl(data_path)):
            try:
                prompt = prompts[task].format(**example)
            except KeyError as exc:
                raise RuntimeError(
                    f"{data_path} sample {source_index} lacks prompt field {exc}"
                ) from exc
            full_ids = encode_prompt(tokenizer, prompt, task)
            candidates.append((len(full_ids), source_index, full_ids, example))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        chosen = candidates[: args.max_samples]
        for rank, (full_length, source_index, full_ids, example) in enumerate(chosen):
            input_ids, truncated = middle_truncate(full_ids, args.max_length)
            selected_records.append(
                {
                    "sample_id": f"{task}:{source_index}",
                    "task": task,
                    "source_index": int(source_index),
                    "longest_rank": int(rank),
                    "source_length": example.get("length"),
                    "full_prompt_tokens": int(full_length),
                    "prompt_tokens": len(input_ids),
                    "truncated": bool(truncated),
                    "answers": example.get("answers"),
                    "all_classes": example.get("all_classes"),
                    "input_ids": input_ids,
                }
            )
        print(
            f"[longbench_select] task={task} total={len(candidates)} "
            f"selected={len(chosen)} lengths={[item[0] for item in chosen]}",
            flush=True,
        )

    args.out_root.mkdir(parents=True, exist_ok=True)
    temporary = prepared_path.with_suffix(prepared_path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for record in selected_records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(temporary, prepared_path)
    finally:
        temporary.unlink(missing_ok=True)
    atomic_json(
        config_path,
        {**desired, "sample_count": len(selected_records), "created_at": time.strftime("%Y-%m-%d %H:%M:%S")},
    )
    print(f"[prepared_data] samples={len(selected_records)} path={prepared_path}", flush=True)
    return prepared_path


def collection_config(args: argparse.Namespace, prepared_path: Path) -> Dict:
    return {
        "schema": COLLECTION_SCHEMA,
        "version": COLLECTION_VERSION,
        "training_corpus": "longbench",
        "layers": args.layers,
        "sparse_layers": args.layers,
        "coverage_tau": float(args.tau),
        "dynamic_budget_mode": "coverage_tau",
        "tasks": args.tasks,
        "max_samples_per_task": int(args.max_samples),
        "max_length": int(args.max_length),
        "collect_max_new_tokens": int(args.collect_max_new_tokens),
        "model": args.model,
        "modelname": args.modelname,
        "longbench_script": str(args.longbench_script),
        "longbench_data_root": str(args.longbench_data_root),
        "prepared_data": str(prepared_path),
        "sparse_indexer_fused_score": True,
        "fast_gqa_gain_enabled": False,
        "all_non_target_layers_dense_during_collection": True,
        "layers_before_target_dense": True,
        "only_target_layer_sparse_per_worker": True,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def validate_existing_collection(args: argparse.Namespace, desired: Dict) -> None:
    config_path = args.out_root / "collection_config.json"
    has_dumps = any(args.out_root.glob("layer_*/manifest.jsonl"))
    if not has_dumps or not config_path.is_file():
        if has_dumps:
            raise SystemExit(f"{args.out_root} has dumps but no collection_config.json")
        return
    existing = json.loads(config_path.read_text(encoding="utf-8"))
    exact_keys = (
        "schema", "version", "training_corpus", "layers", "coverage_tau", "tasks",
        "max_samples_per_task", "max_length", "model", "modelname", "prepared_data",
        "only_target_layer_sparse_per_worker",
    )
    mismatches = [key for key in exact_keys if existing.get(key) != desired.get(key)]
    if mismatches:
        raise SystemExit(
            f"{args.out_root} contains incompatible collection data ({mismatches}); "
            "use a fresh --out_root"
        )


def layer_dir(root: Path, layer: int) -> Path:
    return root / f"layer_{layer:02d}"


def layer_training_path(root: Path, layer: int) -> Path:
    return root / "layer_training_files" / f"layer_{layer:02d}.pt"


def manifest_entries(dump_dir: Path, layer: int) -> List[Tuple[int, Path, Dict]]:
    path = dump_dir / "manifest.jsonl"
    by_sample: Dict[str, Tuple[int, Path, Dict]] = {}
    if not path.is_file():
        return []
    for line_number, item in enumerate(iter_jsonl(path), start=1):
        if int(item.get("layer", -1)) != layer:
            continue
        dump_path = dump_dir / str(item.get("dump_file", ""))
        if not item.get("dump_exists", False) or not dump_path.is_file():
            continue
        sample_id = str(item.get("sample_id") or f"dump:{item.get('dump_index')}:{line_number}")
        by_sample[sample_id] = (int(item["dump_index"]), dump_path, item)
    return sorted(by_sample.values(), key=lambda entry: (entry[0], str(entry[1])))


def completed_sample_ids(dump_dir: Path, layer: int) -> set[str]:
    return {str(item.get("sample_id")) for _, _, item in manifest_entries(dump_dir, layer)}


def next_dump_index(dump_dir: Path, layer: int) -> int:
    entries = manifest_entries(dump_dir, layer)
    return 0 if not entries else max(entry[0] for entry in entries) + 1


def run_worker(args: argparse.Namespace) -> None:
    if args.worker_layer is None or args.prepared_data is None:
        raise SystemExit("--worker requires --worker_layer and --prepared_data")
    layer = int(args.worker_layer)
    dump_dir = layer_dir(args.out_root, layer)
    dump_dir.mkdir(parents=True, exist_ok=True)
    records = list(iter_jsonl(args.prepared_data))
    completed = set() if args.no_resume else completed_sample_ids(dump_dir, layer)
    pending = [record for record in records if str(record["sample_id"]) not in completed]
    if not pending:
        print(f"[worker_complete] layer={layer} samples={len(records)}", flush=True)
        return

    # SGLang and llama.py are imported only after the parent fixed this worker's env.
    import sglang as sgl

    model = sgl.Engine(
        attention_backend="flashinfer",
        model_path=args.model,
        base_gpu_id=args.base_gpu_id,
        disable_cuda_graph=True,
        enable_torch_compile=False,
        mem_fraction_static=args.mem_fraction_static,
        disable_radix_cache=True,
        chunked_prefill_size=-1,
    )
    sampling_params = {
        "temperature": 0,
        "top_p": 1.0,
        "min_new_tokens": 1,
        "max_new_tokens": args.collect_max_new_tokens,
    }
    manifest_path = dump_dir / "manifest.jsonl"
    dump_index = next_dump_index(dump_dir, layer)
    try:
        for record in pending:
            expected_file = f"longbench_{dump_index:06d}_layer{layer}.pt"
            expected_path = dump_dir / expected_file
            try:
                model.generate(input_ids=record["input_ids"], sampling_params=sampling_params)
                model.flush_cache()
            except SystemExit as exc:
                if exc.code not in (None, 0):
                    raise
            if not expected_path.is_file():
                raise RuntimeError(
                    f"layer {layer} sample {record['sample_id']} did not create {expected_path}"
                )
            item = {
                "dump_index": dump_index,
                "dump_file": expected_file,
                "dump_path": str(expected_path.resolve()),
                "dump_exists": True,
                "layer": layer,
                "sample_id": record["sample_id"],
                "task": record["task"],
                "source_index": record["source_index"],
                "longest_rank": record["longest_rank"],
                "full_prompt_tokens": record["full_prompt_tokens"],
                "prompt_tokens": record["prompt_tokens"],
                "truncated": record["truncated"],
                "coverage_tau": float(args.tau),
                "sparse_layers": [layer],
            }
            with manifest_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(
                f"[worker_dump] layer={layer} sample={record['sample_id']} "
                f"tokens={record['prompt_tokens']} path={expected_path}",
                flush=True,
            )
            dump_index += 1
    finally:
        shutdown = getattr(model, "shutdown", None)
        if callable(shutdown):
            shutdown()


def worker_command(args: argparse.Namespace, layer: int, prepared_path: Path) -> List[str]:
    command = [
        str(args.python), str(Path(__file__).resolve()), "--worker",
        "--out_root", str(args.out_root), "--worker_layer", str(layer),
        "--prepared_data", str(prepared_path), "--tau", repr(float(args.tau)),
        "--model", args.model, "--modelname", args.modelname,
        "--longbench_script", str(args.longbench_script),
        "--longbench_data_root", str(args.longbench_data_root),
        "--max_samples", str(args.max_samples), "--max_length", str(args.max_length),
        "--collect_max_new_tokens", str(args.collect_max_new_tokens),
        "--base_gpu_id", str(args.base_gpu_id),
        "--mem_fraction_static", str(args.mem_fraction_static),
        "--layers", str(layer),
    ]
    if args.no_resume:
        command.append("--no_resume")
    if args.no_exit_after_dump:
        command.append("--no_exit_after_dump")
    return command


def worker_env(args: argparse.Namespace, layer: int, dump_dir: Path) -> Dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "SPARSE_INDEXER_LAYERS": str(layer),
            "SPARSE_INDEXER_TAU": repr(float(args.tau)),
            "SPARSE_O_PROJ_FAST_GQA_GAIN": "0",
            "FUSEKERNELFAST": "0",
            "SPARSE_O_PROJ_DUMP_DIR": str(dump_dir),
            "SPARSE_O_PROJ_DUMP_LAYER": str(layer),
            "SPARSE_O_PROJ_DUMP_PREFIX": "longbench",
            "SPARSE_O_PROJ_DUMP_START_INDEX": str(next_dump_index(dump_dir, layer)),
            "SPARSE_O_PROJ_DUMP_EXIT_AFTER": "0" if args.no_exit_after_dump else "1",
        }
    )
    for old_name in (
        "SPARSE_RAT_MODE", "SPARSE_RAT_SINGLE_LAYER", "SPARSE_RAT_SINGLE_LAYER_RATIO",
        "SPARSE_O_PROJ_GAIN_COEFFS", "SPARSE_O_PROJ_GQA_GAIN_COEFF_FILE",
        "SPARSE_O_PROJ_GQA_GAIN_COEFFS", "SPARSE_O_PROJ_GQA_GAIN_TREE_PATH",
    ):
        env.pop(old_name, None)
    return env


def run_layer(args: argparse.Namespace, layer: int, prepared_path: Path) -> None:
    dump_dir = layer_dir(args.out_root, layer)
    dump_dir.mkdir(parents=True, exist_ok=True)
    expected = sum(1 for _ in iter_jsonl(prepared_path))
    complete = len(completed_sample_ids(dump_dir, layer))
    if not args.no_resume and complete >= expected:
        print(f"[layer_precheck_skip] layer={layer} samples={complete}/{expected}", flush=True)
        return
    command = worker_command(args, layer, prepared_path)
    print(
        f"[collect_layer] layer={layer} tau={args.tau:.10g} "
        f"samples={complete}/{expected} only_sparse_layer={layer}",
        flush=True,
    )
    subprocess.run(
        command,
        cwd=TS_ROOT,
        env=worker_env(args, layer, dump_dir),
        check=True,
    )


def build_layer_training_file(args: argparse.Namespace, layer: int) -> None:
    dump_dir = layer_dir(args.out_root, layer)
    entries = manifest_entries(dump_dir, layer)
    if not entries:
        raise RuntimeError(f"no valid raw dumps found for layer {layer} in {dump_dir}")
    output_path = layer_training_path(args.out_root, layer)
    newest_mtime = max(path.stat().st_mtime_ns for _, path, _ in entries)
    if (
        output_path.is_file()
        and not args.rebuild_layer_file
        and output_path.stat().st_mtime_ns >= newest_mtime
    ):
        print(f"[layer_training_file_skip] layer={layer} path={output_path}", flush=True)
        return

    import torch
    from gqa_gain_features import FEATURE_NAMES, FEATURE_SCHEMA, build_gqa8_features_from_dump

    feature_parts = []
    sparse_l2_parts = []
    dense_l2_parts = []
    offsets = [0]
    samples = []
    for dump_index, dump_path, manifest_item in entries:
        data = torch.load(dump_path, map_location="cpu", weights_only=True)
        metadata = data.get("metadata", {})
        if int(metadata.get("layer", -1)) != layer:
            raise RuntimeError(f"{dump_path} has the wrong layer")
        dump_tau = float(metadata.get("coverage_tau", float("nan")))
        if not math.isclose(dump_tau, args.tau, rel_tol=1e-9, abs_tol=1e-12):
            raise RuntimeError(
                f"{dump_path} used tau={dump_tau}, expected collection tau={args.tau}"
            )
        if bool(metadata.get("fast_gqa_gain_enabled", False)):
            raise RuntimeError(f"{dump_path} was collected with fast GQA gain enabled")
        _, features = build_gqa8_features_from_dump(data)
        sparse_l2 = data["selected_sparse_o_proj_l2"].to(torch.float32).reshape(-1)
        dense_l2 = data["selected_dense_o_proj_l2"].to(torch.float32).reshape(-1)
        if features.shape[0] != sparse_l2.numel() or sparse_l2.shape != dense_l2.shape:
            raise RuntimeError(f"row count mismatch in {dump_path}")
        feature_parts.append(features.to(torch.float32).contiguous())
        sparse_l2_parts.append(sparse_l2.contiguous())
        dense_l2_parts.append(dense_l2.contiguous())
        offsets.append(offsets[-1] + sparse_l2.numel())
        samples.append(
            {
                "dump_index": dump_index,
                "dump_file": dump_path.name,
                "sample_id": manifest_item.get("sample_id"),
                "task": manifest_item.get("task"),
                "source_index": manifest_item.get("source_index"),
                "longest_rank": manifest_item.get("longest_rank"),
                "full_prompt_tokens": manifest_item.get("full_prompt_tokens"),
                "prompt_tokens": manifest_item.get("prompt_tokens"),
                "sequence_len": metadata.get("sequence_len"),
                "configured_ratio": metadata.get("configured_rat"),
            }
        )

    payload = {
        "format": "gqa_sparse_dense_l2_layer_training",
        "format_version": 1,
        "metadata": {
            "layer": layer,
            "sample_count": len(entries),
            "row_count": offsets[-1],
            "feature_schema": FEATURE_SCHEMA,
            "feature_names": list(FEATURE_NAMES),
            "feature_dtype": "torch.float32",
            "l2_dtype": "torch.float32",
            "training_corpus": "longbench",
            "longbench_tasks": args.tasks,
            "longest_samples_per_task": int(args.max_samples),
            "dynamic_budget_mode": "coverage_tau",
            "coverage_tau": float(args.tau),
            "sparse_layers": args.layers,
            "collection_sparse_layers": [layer],
            "sparse_indexer_fused_score": True,
            "fast_gqa_gain_enabled": False,
            "layers_before_target_dense": True,
            "only_target_layer_sparse": True,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "features": torch.cat(feature_parts, dim=0),
        "sparse_l2": torch.cat(sparse_l2_parts, dim=0),
        "dense_l2": torch.cat(dense_l2_parts, dim=0),
        "sample_row_offsets": torch.tensor(offsets, dtype=torch.int64),
        "samples": samples,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)
    print(
        f"[layer_training_file] layer={layer} tau={args.tau:.10g} "
        f"samples={len(entries)} rows={offsets[-1]} path={output_path}",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    prompts, _ = configure_args(args)
    if args.worker:
        run_worker(args)
        return

    args.out_root.mkdir(parents=True, exist_ok=True)
    prepared_path = prepare_longbench_data(args, prompts)
    config = collection_config(args, prepared_path)
    validate_existing_collection(args, config)
    atomic_json(args.out_root / "collection_config.json", config)
    if args.prepare_only:
        return

    for layer in args.layers:
        run_layer(args, layer, prepared_path)
        if not args.no_build_layer_file:
            build_layer_training_file(args, layer)


if __name__ == "__main__":
    main()
