import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional


SCRIPT_DIR = Path(__file__).resolve().parent
TS_ROOT = Path(os.environ.get("DYNAMIC_RAT_ROOT", SCRIPT_DIR)).expanduser().resolve()
TS_PYTHON = Path(sys.executable).resolve()
DEFAULT_CUDA_HOME = Path(
    os.environ.get("CUDA_HOME", "/usr/local/cuda")
).expanduser().resolve()
DEFAULT_BALANCED_TREE_COEFF_FILE = (
    Path(os.environ["GQA_GAIN_COEFF_FILE"]).expanduser().resolve()
    if os.environ.get("GQA_GAIN_COEFF_FILE")
    else None
)
DEFAULT_SAVE_ROOT = TS_ROOT / "runs/ruler"
DEFAULT_SPARSE_LAYERS = tuple(range(15, 31))
ISOLATED_RUNTIME_GPU_ID = 0
CHUNKED_PREFILL_SIZE = -1
FULL_ATTENTION_MODE = "full_attention"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run RULER with one-step Newton MDEP Fisher-Rao CDF budgets."
        )
    )
    parser.add_argument(
        "--coeff_file",
        type=Path,
        default=DEFAULT_BALANCED_TREE_COEFF_FILE,
    )
    parser.add_argument("--save_root", type=Path, default=DEFAULT_SAVE_ROOT)
    parser.add_argument(
        "--gain_modes",
        nargs="+",
        choices=[FULL_ATTENTION_MODE, "per_layer"],
        default=["per_layer"],
        help=(
            "Evaluation modes. full_attention bypasses the sparse indexer, "
            "RAT budget, and GQA gain paths."
        ),
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=float(os.environ.get("SPARSE_INDEXER_TAU", "0.15")),
        help="Allowable tail probability mass; <= 0 uses dense attention.",
    )
    parser.add_argument(
        "--sparse_layers",
        type=int,
        nargs="+",
        default=list(DEFAULT_SPARSE_LAYERS),
        help="Exactly 16 sparse transformer layer ids (default: 15 through 30).",
    )
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--ruler_lengths", type=int, nargs="+", default=[16384])
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--base_gpu_id", type=int, default=0)
    parser.add_argument("--mem_fraction_static", type=float, default=0.792)
    parser.add_argument("--override_max_new_tokens", type=int, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--python", type=Path, default=TS_PYTHON)
    parser.add_argument("--ruler_script", type=Path, default=TS_ROOT / "ruler.py")
    parser.add_argument("--cpu_tree_threads", type=int, default=4)
    parser.add_argument(
        "--cpu_tree_early_h2d",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enqueue CPU gain H2D immediately when CPU inference finishes so "
            "the return copy can overlap GPU gather and sparse attention."
        ),
    )
    parser.add_argument(
        "--cpu_assume_contiguous_positions",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "For zero-based contiguous prefill positions, reconstruct positions "
            "on CPU and transfer only top-k indices."
        ),
    )
    parser.add_argument(
        "--fuse_kernel_fast",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Master acceleration switch: enable fused score/top-k, CUDA dynamic "
            "budget, sparse attention output, and fused sparse O+gain."
        ),
    )
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--skip_score", action="store_true")
    parser.add_argument("--extra_ruler_args", nargs=argparse.REMAINDER, default=[])
    return parser.parse_args()


SUPPORTED_GAIN_MODEL_TYPES = {
    "balanced_regression_tree",
}


def validate_gain_coeff_file(
    coeff_file: Path, gain_modes: List[str]
) -> tuple[Path, str]:
    coeff_file = coeff_file.expanduser().resolve()
    try:
        with coeff_file.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception as exc:
        raise SystemExit(
            f"failed to read gain coefficient file {coeff_file}: {exc}"
        ) from exc

    root_model_type = str(payload.get("model_type", "")).lower()
    if root_model_type not in SUPPORTED_GAIN_MODEL_TYPES:
        raise SystemExit(
            f"unsupported gain model_type {root_model_type!r}: {coeff_file}"
        )
    for gain_mode in gain_modes:
        selected = (
            next(iter((payload.get("layers") or {}).values()), None)
        )
        if not isinstance(selected, dict):
            raise SystemExit(
                f"coefficient file has no usable {gain_mode!r} payload: {coeff_file}"
            )
        selected_model_type = str(selected.get("model_type", "")).lower()
        if selected_model_type not in SUPPORTED_GAIN_MODEL_TYPES:
            raise SystemExit(
                f"unsupported {gain_mode!r} gain model_type "
                f"{selected_model_type!r}: {coeff_file}"
            )
        if selected_model_type != root_model_type:
            raise SystemExit(
                f"root model_type {root_model_type!r} does not match "
                f"{gain_mode!r} payload model_type {selected_model_type!r}"
            )
    return coeff_file, root_model_type


def build_ruler_command(
    args: argparse.Namespace,
    mode: str,
    save_dir: Path,
    stats_file: Path,
) -> List[str]:
    sparse_tau = 0.0 if mode == FULL_ATTENTION_MODE else args.tau
    cmd = [
        str(args.python),
        str(args.ruler_script),
        "--save_dir",
        str(save_dir),
        "--base_gpu_id",
        str(ISOLATED_RUNTIME_GPU_ID),
        "--mem_fraction_static",
        str(args.mem_fraction_static),
        "--chunked_prefill_size",
        str(CHUNKED_PREFILL_SIZE),
        "--sparse_tau",
        repr(sparse_tau),
        "--sparse_layers",
        *[str(layer) for layer in args.sparse_layers],
        "--ruler_lengths",
        *[str(length) for length in args.ruler_lengths],
    ]
    if mode == FULL_ATTENTION_MODE:
        cmd.append("--full_attention_baseline")
    else:
        cmd.extend(["--sparse_stats_file", str(stats_file)])
    if args.model:
        cmd.extend(["--model", args.model])
    if args.tasks:
        cmd.extend(["--tasks", *args.tasks])
    if args.max_samples is not None:
        cmd.extend(["--max_samples", str(args.max_samples)])
    if args.override_max_new_tokens is not None:
        cmd.extend(
            ["--override_max_new_tokens", str(args.override_max_new_tokens)]
        )
    if args.no_resume:
        cmd.append("--no_resume")
    if args.skip_score:
        cmd.append("--skip_score")
    cmd.extend(args.extra_ruler_args)
    return cmd


def combined_environment(
    args: argparse.Namespace,
    mode: str,
    coeff_file: Optional[Path],
    stats_file: Path,
) -> Dict[str, str]:
    env = os.environ.copy()
    for name in list(env):
        if name.startswith(
            ("SPARSE_RAT_", "SPARSE_INDEXER_", "SPARSE_O_PROJ_")
        ):
            env.pop(name, None)
    env.pop("SPARSE_FULL_ATTENTION_BASELINE", None)
    env.pop("FUSEKERNELFAST", None)
    env.pop("fusekernelfast", None)

    env_prefix = args.python.expanduser().resolve().parent.parent
    cuda_home = DEFAULT_CUDA_HOME
    path_entries = [str(cuda_home / "bin"), str(env_prefix / "bin")]
    if env.get("PATH"):
        path_entries.append(env["PATH"])
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": str(args.base_gpu_id),
            "CUDA_HOME": str(cuda_home),
            "NVCC": str(cuda_home / "bin" / "nvcc"),
            "CONDA_PREFIX": str(env_prefix),
            "PATH": os.pathsep.join(path_entries),
        }
    )
    if mode == FULL_ATTENTION_MODE:
        env.update(
            {
                "SPARSE_FULL_ATTENTION_BASELINE": "1",
                "SPARSE_INDEXER_TAU": "0.0",
                "SPARSE_INDEXER_LAYERS": ",".join(
                    str(layer) for layer in args.sparse_layers
                ),
                "SPARSE_O_PROJ_FAST_GQA_GAIN": "0",
                "FUSEKERNELFAST": "0",
            }
        )
        return env

    env.update(
        {
            "SPARSE_FULL_ATTENTION_BASELINE": "0",
            "SPARSE_INDEXER_TAU": repr(args.tau),
            "SPARSE_INDEXER_LAYERS": ",".join(
                str(layer) for layer in args.sparse_layers
            ),
            "SPARSE_INDEXER_STATS_FILE": str(stats_file),
            "SPARSE_O_PROJ_FAST_GQA_GAIN": "1",
            "SPARSE_O_PROJ_GQA_GAIN_COEFF_MODE": mode,
            "SPARSE_O_PROJ_GQA_GAIN_CPU_TREE_THREADS": str(
                max(1, args.cpu_tree_threads)
            ),
            "SPARSE_O_PROJ_GQA_GAIN_CPU_TREE_EARLY_H2D": (
                "1" if args.cpu_tree_early_h2d else "0"
            ),
            "SPARSE_O_PROJ_GQA_GAIN_CPU_ASSUME_CONTIGUOUS_POSITIONS": (
                "1" if args.cpu_assume_contiguous_positions else "0"
            ),
            "FUSEKERNELFAST": "1" if args.fuse_kernel_fast else "0",
        }
    )
    if coeff_file is not None:
        env["SPARSE_O_PROJ_GQA_GAIN_COEFF_FILE"] = str(coeff_file)
    else:
        env.pop("SPARSE_O_PROJ_GQA_GAIN_COEFF_FILE", None)
    return env


def run_gain_mode(
    args: argparse.Namespace,
    mode: str,
    coeff_file: Optional[Path],
) -> None:
    save_dir = args.save_root / mode
    save_dir.mkdir(parents=True, exist_ok=True)
    stats_file = save_dir / "sparse_kkeep_runtime.jsonl"
    if args.no_resume:
        stats_file.unlink(missing_ok=True)
    cmd = build_ruler_command(args, mode, save_dir, stats_file)
    env = combined_environment(args, mode, coeff_file, stats_file)
    attention_mode = (
        "full_attention" if mode == FULL_ATTENTION_MODE
        else "dense" if args.tau <= 0.0
        else "sparse"
    )
    effective_tau = 0.0 if mode == FULL_ATTENTION_MODE else args.tau

    print(
        f"[combined_eval] mode={mode} save_dir={save_dir} "
        f"attention_mode={attention_mode} tau={effective_tau:.10g} "
        f"sparse_layers={args.sparse_layers}",
        flush=True,
    )
    print(
        f"[combined_eval_gpu] physical_gpu={args.base_gpu_id} "
        f"CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']} "
        f"runtime_base_gpu_id={ISOLATED_RUNTIME_GPU_ID}",
        flush=True,
    )
    print("[combined_eval_cmd] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=TS_ROOT, env=env, check=True)


def collect_attention_summaries(args: argparse.Namespace) -> Dict[str, object]:
    summaries: Dict[str, object] = {}
    for gain_mode in args.gain_modes:
        samples = []
        prediction_root = args.save_root / gain_mode / "ruler_onelaygain"
        for prediction_file in sorted(prediction_root.glob("*/*.jsonl")):
            with prediction_file.open("r", encoding="utf-8") as f:
                for line_number, line in enumerate(f, start=1):
                    if not line.strip():
                        continue
                    prediction = json.loads(line)
                    stats = prediction.get("attention_stats")
                    if stats is None:
                        stats = prediction.get("sparse_kkeep")
                    if stats is None:
                        continue
                    samples.append(
                        {
                            "prediction_file": str(prediction_file),
                            "line": line_number,
                            "index": prediction.get("index"),
                            "prompt_tokens": prediction.get("prompt_tokens"),
                            "prefill_seconds": prediction.get(
                                "prefill_seconds"
                            ),
                            "generation_seconds": prediction.get(
                                "generation_seconds"
                            ),
                            **stats,
                        }
                    )
        summaries[gain_mode] = samples
        summary_path = args.save_root / gain_mode / "sparse_kkeep_summary.json"
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(samples, f, ensure_ascii=False, indent=2)
        attention_summary_path = (
            args.save_root / gain_mode / "attention_runtime_summary.json"
        )
        with attention_summary_path.open("w", encoding="utf-8") as f:
            json.dump(samples, f, ensure_ascii=False, indent=2)
        if gain_mode == FULL_ATTENTION_MODE:
            full_attention_path = (
                args.save_root / gain_mode / "full_attention_summary.json"
            )
            with full_attention_path.open("w", encoding="utf-8") as f:
                json.dump(samples, f, ensure_ascii=False, indent=2)
        if samples:
            sample = samples[-1]
            print(
                "[combined_eval_attention_sample] "
                + json.dumps(sample, ensure_ascii=False, sort_keys=True),
                flush=True,
            )
    return summaries


def collect_scores(args: argparse.Namespace) -> None:
    summary = {}
    for gain_mode in args.gain_modes:
        results = (
            args.save_root
            / gain_mode
            / "ruler_onelaygain"
            / "results.csv"
        )
        if results.exists():
            summary[gain_mode] = results.read_text(encoding="utf-8")
    with (args.save_root / "score_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()
    if args.base_gpu_id < 0:
        raise SystemExit("--base_gpu_id must be non-negative")
    if not math.isfinite(args.tau):
        raise SystemExit("--tau must be finite; values <= 0 use dense")
    if len(args.sparse_layers) != 16 or len(set(args.sparse_layers)) != 16:
        raise SystemExit("--sparse_layers must contain exactly 16 unique layer ids")
    if any(layer < 0 for layer in args.sparse_layers):
        raise SystemExit("--sparse_layers cannot contain negative layer ids")
    if args.cpu_tree_threads < 1:
        raise SystemExit("--cpu_tree_threads must be positive")

    args.save_root = args.save_root.expanduser().resolve()
    method_modes = [
        mode for mode in args.gain_modes if mode != FULL_ATTENTION_MODE
    ]
    coeff_file = None
    coeff_model_type = None
    if method_modes:
        coeff_file, coeff_model_type = validate_gain_coeff_file(
            args.coeff_file or TS_ROOT / "checkpoints" / f"gain_tau{args.tau:.15g}.json",
            method_modes,
        )
    if not args.python.is_file():
        raise SystemExit(f"Python executable does not exist: {args.python}")
    if not args.ruler_script.is_file():
        raise SystemExit(f"RULER script does not exist: {args.ruler_script}")

    args.save_root.mkdir(parents=True, exist_ok=True)
    config = {
        "attention_modes": {
            mode: (
                "full_attention"
                if mode == FULL_ATTENTION_MODE
                else "dense" if args.tau <= 0.0
                else "sparse"
            )
            for mode in args.gain_modes
        },
        "tau": args.tau,
        "sparse_layers": args.sparse_layers,
        "coeff_file": None if coeff_file is None else str(coeff_file),
        "coeff_model_type": coeff_model_type,
        "gain_modes": args.gain_modes,
        "tasks": args.tasks,
        "ruler_lengths": args.ruler_lengths,
        "max_samples": args.max_samples,
        "base_gpu_id": args.base_gpu_id,
        "runtime_base_gpu_id": ISOLATED_RUNTIME_GPU_ID,
        "cuda_visible_devices": str(args.base_gpu_id),
        "mem_fraction_static": args.mem_fraction_static,
        "chunked_prefill_size": CHUNKED_PREFILL_SIZE,
        "cpu_tree_threads": max(1, args.cpu_tree_threads),
        "cpu_tree_early_h2d": args.cpu_tree_early_h2d,
        "cpu_assume_contiguous_positions": args.cpu_assume_contiguous_positions,
        "features": {
            "mdep_one_step_newton_cdf_budget": args.tau > 0.0,
            "fused_indexer_score": True,
            "fast_gqa_gain": bool(method_modes),
            "all_fast_kernels": args.fuse_kernel_fast,
            "fused_indexer_kernel": args.fuse_kernel_fast,
            "fused_dynamic_budget_kernel": args.fuse_kernel_fast,
            "fused_sparse_o_proj_gain_kernel": args.fuse_kernel_fast,
            "per_sample_kkeep_squared": args.tau > 0.0,
            "full_attention_baseline": (
                FULL_ATTENTION_MODE in args.gain_modes
            ),
            "per_sample_prefill_seconds": True,
        },
        "environment": {
            "SPARSE_INDEXER_TAU": repr(args.tau),
            "SPARSE_INDEXER_LAYERS": ",".join(
                str(layer) for layer in args.sparse_layers
            ),
            "FUSEKERNELFAST": "1" if args.fuse_kernel_fast else "0",
            "SPARSE_O_PROJ_FAST_GQA_GAIN": "1" if method_modes else "0",
            "SPARSE_O_PROJ_GQA_GAIN_CPU_TREE_EARLY_H2D": (
                "1" if args.cpu_tree_early_h2d else "0"
            ),
            "SPARSE_O_PROJ_GQA_GAIN_CPU_ASSUME_CONTIGUOUS_POSITIONS": (
                "1" if args.cpu_assume_contiguous_positions else "0"
            ),
            "CUDA_VISIBLE_DEVICES": str(args.base_gpu_id),
        },
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with (args.save_root / "eval_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    for gain_mode in args.gain_modes:
        run_gain_mode(args, gain_mode, coeff_file)
    collect_scores(args)
    collect_attention_summaries(args)


if __name__ == "__main__":
    main()
