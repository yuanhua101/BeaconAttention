#!/usr/bin/env python3
"""Fit balanced CatBoost regression-tree GQA o_proj L2 gain models.

CatBoost's default/symmetric grow policy produces oblivious trees: every level
of a tree uses one split shared by all nodes at that depth.  That is a balanced
tree layout and is much friendlier to SIMD inference than arbitrary LightGBM
trees, because a whole group of boosting rounds can be evaluated lane-wise.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional


DEFAULT_THREADS = 24
DEFAULT_INTEROP_THREADS = 1
SCRIPT_DIR = Path(__file__).resolve().parent
TS_ROOT = Path(os.environ.get("DYNAMIC_RAT_ROOT", SCRIPT_DIR)).expanduser().resolve()
DEFAULT_OUT_DIR = TS_ROOT / "runs/predictors"
DEFAULT_DUMP_ROOT = TS_ROOT / "runs/gain_dumps"
DEFAULT_LAYERS = list(range(15, 31))
FEATURE_INPUT_DTYPE = "float32"
LAYER_TRAINING_FORMAT = "gqa_sparse_dense_l2_layer_training"
LAYER_TRAINING_FORMAT_VERSION = 1
COLLECTION_SCHEMA = "dynamic_sparse_gqa_gain_longbench"
COLLECTION_VERSION = 1


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def env_positive_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return max(int(raw), 1)
    except ValueError:
        return default


def preparse_thread_args() -> tuple[int, int]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--threads",
        type=positive_int,
        default=env_positive_int("GQA_GAIN_TREE_THREADS", DEFAULT_THREADS),
    )
    parser.add_argument(
        "--interop_threads",
        type=positive_int,
        default=env_positive_int("GQA_GAIN_TREE_INTEROP_THREADS", DEFAULT_INTEROP_THREADS),
    )
    args, _ = parser.parse_known_args()
    return args.threads, args.interop_threads


SCRIPT_THREADS, SCRIPT_INTEROP_THREADS = preparse_thread_args()
for env_name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[env_name] = str(SCRIPT_THREADS)

import torch
from tqdm import tqdm

from gqa_gain_features import (
    FEATURE_NAMES,
    FEATURE_SCHEMA,
    layer_dir,
    load_dump_example,
    load_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit CatBoost balanced/symmetric regression-tree GQA o_proj L2 gain "
            "models from every available layer dump."
        )
    )
    parser.add_argument("--dump_root", type=Path, default=DEFAULT_DUMP_ROOT)
    parser.add_argument(
        "--dump_source",
        choices=("auto", "layer_training_files", "raw_dumps"),
        default="auto",
        help=(
            "PT input layout below --dump_root. auto prefers collector-built "
            "layer_training_files/layer_XX.pt and falls back to raw layer_XX/*.pt dumps."
        ),
    )
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Optional subset of the sparse layers in collection_config.json. "
            "Default: train every collected sparse layer."
        ),
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=0.15,
        help=(
            "Expected dynamic discarded-mass threshold. The collector value is "
            "used by default; a supplied value must match it exactly."
        ),
    )
    parser.add_argument(
        "--coeff_type",
        choices=["per_layer"],
        default="per_layer",
    )
    parser.add_argument("--max_layer_id", type=int, default=31)
    parser.add_argument(
        "--num_boost_round",
        type=positive_int,
        default=16,
        help="Number of CatBoost symmetric trees.",
    )
    parser.add_argument("--learning_rate", type=float, default=0.1)
    parser.add_argument(
        "--depth", "--max_depth", dest="depth", type=positive_int, default=6
    )
    parser.add_argument(
        "--l2_leaf_reg",
        "--lambda_l2",
        dest="l2_leaf_reg",
        type=float,
        default=0.0,
    )
    parser.add_argument("--random_strength", type=float, default=0.0)
    parser.add_argument("--feature_fraction", type=float, default=1.0)
    parser.add_argument(
        "--bootstrap_type",
        choices=("No", "Bernoulli", "MVS", "Bayesian"),
        default="No",
    )
    parser.add_argument(
        "--bagging_fraction",
        "--subsample",
        dest="subsample",
        type=float,
        default=1.0,
    )
    parser.add_argument("--max_bin", type=positive_int, default=255)
    parser.add_argument("--leaf_estimation_iterations", type=positive_int, default=1)
    parser.add_argument(
        "--boosting_type",
        choices=("Plain", "Ordered"),
        default="Plain",
        help="Plain is usually faster and deterministic enough for this offline fit.",
    )
    parser.add_argument(
        "--tree_device",
        choices=("cpu", "gpu", "cuda"),
        default=os.environ.get("GQA_GAIN_TREE_DEVICE", "cpu").strip().lower(),
        help="CatBoost backend. gpu/cuda both map to CatBoost task_type=GPU.",
    )
    parser.add_argument(
        "--gpu_device_id",
        type=int,
        default=int(os.environ.get("GQA_GAIN_TREE_GPU_DEVICE_ID", "0")),
        help="GPU device id for CatBoost GPU backend.",
    )
    parser.add_argument(
        "--check_tree_device",
        action="store_true",
        help="Run a tiny CatBoost fit to verify the selected tree backend, then exit.",
    )
    parser.add_argument("--max_train_rows", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--threads",
        type=positive_int,
        default=SCRIPT_THREADS,
        help="CPU thread count for OMP/MKL/OpenBLAS/NumExpr and torch.",
    )
    parser.add_argument(
        "--catboost_threads",
        type=positive_int,
        default=env_positive_int("GQA_GAIN_CATBOOST_THREADS", min(SCRIPT_THREADS, 24)),
        help="CPU thread count used by CatBoost training. Defaults to min(--threads, 24).",
    )
    parser.add_argument(
        "--interop_threads",
        type=positive_int,
        default=SCRIPT_INTEROP_THREADS,
        help="PyTorch inter-op thread count.",
    )
    parser.add_argument(
        "--allow_writing_files",
        action="store_true",
        help="Allow CatBoost to write its train_dir side files.",
    )
    parser.add_argument(
        "--save_native_models",
        action="store_true",
        help="Also save CatBoost .cbm and CatBoost JSON model dumps beside the compact weights.",
    )
    return parser.parse_args()


def configure_threads(args: argparse.Namespace) -> None:
    for env_name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[env_name] = str(args.threads)
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(args.interop_threads)
    except RuntimeError as exc:
        print(f"warning: torch.set_num_interop_threads failed: {exc}", flush=True)
    print(
        f"threads={args.threads} interop_threads={args.interop_threads} "
        f"catboost_threads={args.catboost_threads} "
        f"torch_num_threads={torch.get_num_threads()} "
        f"torch_num_interop_threads={torch.get_num_interop_threads()}",
        flush=True,
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def dump_paths_for_layer(root: Path, layer: int) -> List[Path]:
    return sorted(layer_dir(root, layer).glob("*.pt"))


def layer_training_path(root: Path, layer: int) -> Path:
    return root / "layer_training_files" / f"layer_{layer:02d}.pt"


def restrict_layers(
    args: argparse.Namespace,
    available_layers: Iterable[int],
    reason: str,
) -> None:
    available = {int(layer) for layer in available_layers}
    skipped = [layer for layer in args.layers if layer not in available]
    if skipped:
        print(
            f"[train_layer_skip] reason={reason} layers={skipped}",
            flush=True,
        )
    args.layers = [layer for layer in args.layers if layer in available]
    selected_layers = set(args.layers)
    args.skipped_layers = [
        layer for layer in args.requested_layers if layer not in selected_layers
    ]
    if not args.layers:
        raise FileNotFoundError(
            f"no requested layers have training data ({reason}); "
            f"requested={args.requested_layers}"
        )


def load_collection_config(args: argparse.Namespace) -> Dict:
    config_path = args.dump_root / "collection_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"missing {config_path}; dynamic-threshold training requires the "
            "collector config so layers and tau cannot be mixed accidentally"
        )
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read collector config {config_path}: {exc}") from exc
    if config.get("schema") != COLLECTION_SCHEMA:
        raise ValueError(
            f"{config_path} has schema={config.get('schema')!r}; "
            f"expected {COLLECTION_SCHEMA!r}"
        )
    if int(config.get("version", -1)) != COLLECTION_VERSION:
        raise ValueError(
            f"{config_path} has unsupported version={config.get('version')!r}"
        )
    if config.get("training_corpus") != "longbench":
        raise ValueError(
            f"{config_path} training_corpus must be 'longbench', got "
            f"{config.get('training_corpus')!r}"
        )
    collected_layers = config.get("sparse_layers", config.get("layers"))
    if not isinstance(collected_layers, list) or not collected_layers:
        raise ValueError(f"{config_path} must contain a non-empty sparse_layers list")
    collected_layers = list(dict.fromkeys(int(layer) for layer in collected_layers))
    tau = float(config.get("coverage_tau", float("nan")))
    if not 0.0 < tau <= 1.0:
        raise ValueError(f"{config_path} has invalid coverage_tau={tau!r}")
    if not bool(config.get("only_target_layer_sparse_per_worker", False)):
        raise ValueError(
            f"{config_path} does not guarantee isolated single-layer collection"
        )
    config["sparse_layers"] = collected_layers
    config["coverage_tau"] = tau
    return config


def configure_training_scope(args: argparse.Namespace) -> None:
    config = load_collection_config(args)
    collected_layers = list(config["sparse_layers"])
    requested = collected_layers if args.layers is None else args.layers
    args.requested_layers = list(dict.fromkeys(int(layer) for layer in requested))
    outside = [layer for layer in args.requested_layers if layer not in collected_layers]
    if outside:
        raise ValueError(
            f"requested layers {outside} were not selected as sparse collector layers; "
            f"available={collected_layers}"
        )
    if not args.requested_layers:
        raise ValueError("no training layers selected")
    config_tau = float(config["coverage_tau"])
    if args.tau is None:
        args.tau = config_tau
    elif not math.isclose(float(args.tau), config_tau, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(
            f"--tau={args.tau} does not match collector coverage_tau={config_tau}"
        )
    args.layers = list(args.requested_layers)
    args.skipped_layers = []
    args.collection_config = config


def resolve_training_source(args: argparse.Namespace) -> str:
    layer_file_layers = [
        layer
        for layer in args.layers
        if layer_training_path(args.dump_root, layer).is_file()
    ]
    raw_dump_layers = [
        layer for layer in args.layers if dump_paths_for_layer(args.dump_root, layer)
    ]

    if args.dump_source == "layer_training_files":
        restrict_layers(args, layer_file_layers, "missing collector layer training file")
        return "layer_training_files"

    if args.dump_source == "raw_dumps":
        restrict_layers(args, raw_dump_layers, "missing raw collector dumps")
        return "raw_dumps"

    if layer_file_layers and len(layer_file_layers) >= len(raw_dump_layers):
        restrict_layers(args, layer_file_layers, "missing collector layer training file")
        return "layer_training_files"
    if raw_dump_layers:
        print(
            "collector layer training files cover fewer layers; falling back to raw dumps",
            flush=True,
        )
        restrict_layers(args, raw_dump_layers, "missing raw collector dumps")
        return "raw_dumps"
    raise FileNotFoundError(
        f"cannot find collector data for requested layers {args.layers} below {args.dump_root}"
    )


def load_layer_training_file(
    root: Path,
    layer: int,
    collection_config: Optional[Dict] = None,
) -> Dict:
    path = layer_training_path(root, layer)
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict):
        raise TypeError(f"{path} must contain a dict, got {type(data).__name__}")
    if data.get("format") != LAYER_TRAINING_FORMAT:
        raise ValueError(
            f"{path} has format={data.get('format')!r}; expected {LAYER_TRAINING_FORMAT!r}"
        )
    if int(data.get("format_version", -1)) != LAYER_TRAINING_FORMAT_VERSION:
        raise ValueError(
            f"{path} has unsupported format_version={data.get('format_version')!r}; "
            f"expected {LAYER_TRAINING_FORMAT_VERSION}"
        )

    metadata = data.get("metadata")
    if not isinstance(metadata, dict):
        raise TypeError(f"{path} is missing dict metadata")
    if int(metadata.get("layer", -1)) != layer:
        raise ValueError(f"{path} contains layer={metadata.get('layer')!r}, expected {layer}")
    if metadata.get("feature_schema") != FEATURE_SCHEMA:
        raise ValueError(
            f"{path} has feature_schema={metadata.get('feature_schema')!r}; "
            f"expected {FEATURE_SCHEMA!r}"
        )
    if list(metadata.get("feature_names", [])) != list(FEATURE_NAMES):
        raise ValueError(f"{path} feature_names do not match the training feature order")
    if collection_config is not None:
        if metadata.get("training_corpus") != "longbench":
            raise ValueError(
                f"{path} training_corpus={metadata.get('training_corpus')!r}; "
                "expected 'longbench'"
            )
        file_tau = float(metadata.get("coverage_tau", float("nan")))
        expected_tau = float(collection_config["coverage_tau"])
        if not math.isclose(file_tau, expected_tau, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                f"{path} coverage_tau={file_tau} does not match collector tau={expected_tau}"
            )
        file_layers = metadata.get("sparse_layers")
        expected_layers = collection_config["sparse_layers"]
        if file_layers != expected_layers:
            raise ValueError(
                f"{path} sparse_layers={file_layers!r} does not match "
                f"collector sparse_layers={expected_layers!r}"
            )
        if metadata.get("collection_sparse_layers") != [layer]:
            raise ValueError(
                f"{path} was not collected with layer {layer} as the only sparse layer"
            )
        if not bool(metadata.get("layers_before_target_dense", False)):
            raise ValueError(f"{path} does not guarantee dense layers before its target")
        if bool(metadata.get("fast_gqa_gain_enabled", True)):
            raise ValueError(f"{path} was collected with fast GQA gain enabled")

    tensors = {}
    for name in ("features", "sparse_l2", "dense_l2"):
        value = data.get(name)
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{path} is missing tensor {name!r}")
        if value.dtype != torch.float32:
            raise TypeError(
                f"{path} tensor {name!r} must be torch.float32 for fp32 tree training, "
                f"got {value.dtype}"
            )
        tensors[name] = value.contiguous()

    features = tensors["features"]
    sparse_l2 = tensors["sparse_l2"]
    dense_l2 = tensors["dense_l2"]
    if features.ndim != 2 or features.shape[1] != len(FEATURE_NAMES):
        raise ValueError(
            f"{path} features must have shape [rows, {len(FEATURE_NAMES)}], "
            f"got {tuple(features.shape)}"
        )
    if sparse_l2.ndim != 1 or dense_l2.ndim != 1:
        raise ValueError(
            f"{path} sparse_l2 and dense_l2 must be 1-D, got "
            f"{tuple(sparse_l2.shape)} and {tuple(dense_l2.shape)}"
        )
    if features.shape[0] != sparse_l2.numel() or sparse_l2.shape != dense_l2.shape:
        raise ValueError(
            f"{path} row count mismatch: features={features.shape[0]}, "
            f"sparse_l2={sparse_l2.numel()}, dense_l2={dense_l2.numel()}"
        )
    row_count = int(metadata.get("row_count", features.shape[0]))
    if row_count != features.shape[0]:
        raise ValueError(
            f"{path} metadata row_count={row_count}, tensor rows={features.shape[0]}"
        )

    sample_count = int(metadata.get("sample_count", len(data.get("samples", []))))
    return {
        "path": path,
        "features": features,
        "sparse_l2": sparse_l2,
        "dense_l2": dense_l2,
        "sample_count": sample_count,
    }


def iter_examples(
    root: Path,
    layers: Iterable[int],
    collection_config: Optional[Dict] = None,
):
    for layer in layers:
        dump_dir = layer_dir(root, layer)
        manifest = load_manifest(dump_dir)
        for path in dump_paths_for_layer(root, layer):
            if collection_config is not None:
                raw = torch.load(path, map_location="cpu", weights_only=True)
                metadata = raw.get("metadata", {})
                dump_tau = float(metadata.get("coverage_tau", float("nan")))
                expected_tau = float(collection_config["coverage_tau"])
                if int(metadata.get("layer", -1)) != layer:
                    raise ValueError(f"{path} contains the wrong layer")
                if not math.isclose(
                    dump_tau, expected_tau, rel_tol=1e-9, abs_tol=1e-12
                ):
                    raise ValueError(
                        f"{path} coverage_tau={dump_tau} does not match "
                        f"collector tau={expected_tau}"
                    )
                if bool(metadata.get("fast_gqa_gain_enabled", False)):
                    raise ValueError(f"{path} was collected with fast GQA gain enabled")
                del raw
            yield layer, load_dump_example(path, manifest)


def valid_rows(
    features: torch.Tensor, sparse_l2: torch.Tensor, dense_l2: torch.Tensor
) -> torch.Tensor:
    return (
        torch.isfinite(features).all(dim=1)
        & torch.isfinite(sparse_l2)
        & torch.isfinite(dense_l2)
        & (sparse_l2.abs() > 1e-12)
    )


def fp32_features(features: torch.Tensor) -> torch.Tensor:
    return features.to(torch.float32).contiguous()


def empty_parts() -> Dict:
    return {"features": [], "target": [], "weight": [], "tokens": 0, "dumps": 0}


def add_parts(
    parts: Dict,
    features: torch.Tensor,
    sparse_l2: torch.Tensor,
    dense_l2: torch.Tensor,
    dump_count: int = 1,
) -> None:
    parts["dumps"] += int(dump_count)
    mask = valid_rows(features, sparse_l2, dense_l2)
    if not bool(mask.any().item()):
        return
    x = fp32_features(features[mask])
    sparse = sparse_l2[mask].to(torch.float32)
    dense = dense_l2[mask].to(torch.float32)
    target_gain = dense / sparse
    weight = (sparse * sparse).clamp_min(1e-12)
    parts["features"].append(x)
    parts["target"].append(target_gain)
    parts["weight"].append(weight)
    parts["tokens"] += int(x.shape[0])


def finalize_parts(parts: Dict, max_rows: Optional[int], seed: int) -> Dict[str, torch.Tensor]:
    if not parts["features"]:
        raise ValueError("no valid rows found for balanced regression-tree training")
    return finalize_training_data(
        torch.cat(parts["features"], dim=0),
        torch.cat(parts["target"], dim=0),
        torch.cat(parts["weight"], dim=0),
        max_rows,
        seed,
    )


def finalize_training_data(
    features: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    max_rows: Optional[int],
    seed: int,
) -> Dict[str, torch.Tensor]:
    if max_rows is not None and max_rows > 0 and features.shape[0] > max_rows:
        generator = torch.Generator()
        generator.manual_seed(seed)
        keep = torch.randperm(features.shape[0], generator=generator)[:max_rows]
        features = features.index_select(0, keep)
        target = target.index_select(0, keep)
        weight = weight.index_select(0, keep)
    return {
        "features": fp32_features(features),
        "target": target.to(torch.float32).contiguous(),
        "weight": weight.to(torch.float32).contiguous(),
    }


def collect_training_parts(args: argparse.Namespace):
    per_layer_parts = {layer: empty_parts() for layer in args.layers}
    if args.resolved_data_source == "layer_training_files":
        for layer in tqdm(
            args.layers,
            total=len(args.layers),
            desc="loading collector layer training files",
            unit="layer",
        ):
            layer_data = load_layer_training_file(
                args.dump_root, layer, args.collection_config
            )
            add_parts(
                per_layer_parts[layer],
                layer_data["features"],
                layer_data["sparse_l2"],
                layer_data["dense_l2"],
                dump_count=layer_data["sample_count"],
            )
        return per_layer_parts

    if args.resolved_data_source != "raw_dumps":
        raise ValueError(f"unsupported PT data source: {args.resolved_data_source}")

    path_count = sum(
        len(dump_paths_for_layer(args.dump_root, layer)) for layer in args.layers
    )
    for layer, example in tqdm(
        iter_examples(args.dump_root, args.layers, args.collection_config),
        total=path_count,
        desc="collecting balanced-tree train rows",
        unit="dump",
    ):
        add_parts(
            per_layer_parts[layer],
            example["features"],
            example["sparse_l2"],
            example["dense_l2"],
        )
    return per_layer_parts


def import_catboost():
    try:
        from catboost import CatBoostRegressor, Pool
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "catboost is required for balanced regression-tree training. "
            "Install it with: pip install catboost"
        ) from exc
    return CatBoostRegressor, Pool


def catboost_params(args: argparse.Namespace) -> Dict:
    bootstrap_type = args.bootstrap_type
    if bootstrap_type == "No" and float(args.subsample) < 1.0:
        bootstrap_type = "Bernoulli"

    params = {
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "iterations": int(args.num_boost_round),
        "learning_rate": float(args.learning_rate),
        "depth": int(args.depth),
        "grow_policy": "SymmetricTree",
        "l2_leaf_reg": float(args.l2_leaf_reg),
        "random_strength": float(args.random_strength),
        "rsm": float(args.feature_fraction),
        "border_count": int(args.max_bin),
        "leaf_estimation_iterations": int(args.leaf_estimation_iterations),
        "boosting_type": args.boosting_type,
        "bootstrap_type": bootstrap_type,
        "nan_mode": "Min",
        "random_seed": int(args.seed),
        "thread_count": int(args.catboost_threads),
        "allow_writing_files": bool(args.allow_writing_files),
        "verbose": False,
    }
    if bootstrap_type in ("Bernoulli", "MVS"):
        params["subsample"] = float(args.subsample)
    if args.tree_device != "cpu":
        params["task_type"] = "GPU"
        params["devices"] = str(args.gpu_device_id)
    else:
        params["task_type"] = "CPU"
    return params


def check_tree_device(args: argparse.Namespace) -> None:
    import numpy as np

    CatBoostRegressor, Pool = import_catboost()
    rng = np.random.default_rng(args.seed)
    features = rng.normal(size=(1024, 8)).astype("float32")
    target = (0.5 * features[:, 0] + features[:, 1] * features[:, 1]).astype("float32")
    weight = np.ones_like(target, dtype="float32")
    params = {
        **catboost_params(args),
        "iterations": 2,
        "depth": min(int(args.depth), 3),
        "border_count": min(int(args.max_bin), 63),
    }
    print(f"checking CatBoost tree_device={args.tree_device} params={params}", flush=True)
    model = CatBoostRegressor(**params)
    model.fit(Pool(features, label=target, weight=weight), verbose=False)
    print(
        f"CatBoost tree_device={args.tree_device} check passed trees={model.tree_count_}",
        flush=True,
    )


def train_model(data: Dict[str, torch.Tensor], feature_names: List[str], args: argparse.Namespace):
    CatBoostRegressor, Pool = import_catboost()
    params = catboost_params(args)
    data["features"] = fp32_features(data["features"])
    data["target"] = data["target"].to(torch.float32).contiguous()
    data["weight"] = data["weight"].to(torch.float32).contiguous()
    for name in ("features", "target", "weight"):
        if data[name].dtype != torch.float32:
            raise TypeError(f"CatBoost {name} must be fp32, got {data[name].dtype}")
    print(f"CatBoost params: {params}", flush=True)
    pool = Pool(
        data["features"].numpy(),
        label=data["target"].numpy(),
        weight=data["weight"].numpy(),
        feature_names=feature_names,
    )
    model = CatBoostRegressor(**params)
    fit_started = time.perf_counter()
    model.fit(pool, verbose=False)
    fit_seconds = time.perf_counter() - fit_started
    learn_rmse = float(model.get_evals_result()["learn"]["RMSE"][-1])
    args.model_fit_seconds.append(float(fit_seconds))
    args.model_final_weighted_mse.append(learn_rmse * learn_rmse)
    print(
        f"CatBoost model.fit seconds={fit_seconds:.6f} "
        f"final_weighted_mse={learn_rmse * learn_rmse:.8g}",
        flush=True,
    )
    return model


def record_training_timing(coeff_payload: Dict, fit_info: Dict, args: argparse.Namespace) -> None:
    per_model_seconds = [float(value) for value in args.model_fit_seconds]
    total_seconds = float(sum(per_model_seconds))
    timing = {
        "training_seconds": total_seconds,
        "per_model_training_seconds": per_model_seconds,
        "per_model_final_weighted_mse": [
            float(value) for value in args.model_final_weighted_mse
        ],
        "timing_scope": "catboost_model_fit_only",
        "includes_data_read": False,
        "includes_pool_construction": False,
        "includes_artifact_write": False,
    }
    coeff_payload["train"].update(timing)
    fit_info.update(timing)
    print(
        f"total_training_seconds={total_seconds:.6f} "
        "(data reads, Pool construction, and artifact writes excluded)",
        flush=True,
    )


def scalar_leaf_value(value) -> float:
    if isinstance(value, list):
        if len(value) != 1:
            raise ValueError(f"expected scalar regression leaf value, got {value}")
        return float(value[0])
    return float(value)


def fp32_scalar(value) -> float:
    return float(torch.tensor(float(value), dtype=torch.float32).item())


def nan_default_bin(name: str) -> bool:
    normalized = str(name or "").lower()
    return normalized in ("max", "astrue", "as_true", "true", "right")


def save_model_json(model, path: Path) -> Dict:
    model.save_model(str(path), format="json")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_catboost_dump(model, args: argparse.Namespace, artifact_prefix: Optional[Path]) -> Dict:
    if args.save_native_models and artifact_prefix is not None:
        artifact_prefix.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(str(artifact_prefix.with_suffix(".cbm")))
        return save_model_json(model, artifact_prefix.with_suffix(".catboost.json"))

    with tempfile.TemporaryDirectory(prefix="gqa_catboost_") as tmp:
        return save_model_json(model, Path(tmp) / "model.json")


def catboost_scale_and_bias(dump: Dict) -> tuple[float, float]:
    scale_and_bias = dump.get("scale_and_bias", [1.0, [0.0]])
    scale = float(scale_and_bias[0]) if scale_and_bias else 1.0
    bias_values = scale_and_bias[1] if len(scale_and_bias) > 1 else [0.0]
    if isinstance(bias_values, list):
        bias = float(bias_values[0]) if bias_values else 0.0
    else:
        bias = float(bias_values)
    return scale, bias


def feature_nan_modes(dump: Dict) -> Dict[int, str]:
    out: Dict[int, str] = {}
    for feature in dump.get("features_info", {}).get("float_features", []):
        flat_index = int(feature.get("flat_feature_index", feature.get("feature_index", -1)))
        if flat_index >= 0:
            out[flat_index] = str(feature.get("nan_value_treatment", "AsFalse"))
    return out


def pack_catboost_tree(tree: Dict, feature_nan_mode: Dict[int, str], scale: float) -> Dict:
    splits = tree.get("splits", [])
    depth = len(splits)
    feature_index = []
    threshold = []
    default_bin = []
    for split in splits:
        split_type = split.get("split_type", "FloatFeature")
        if split_type != "FloatFeature":
            raise ValueError(f"unsupported CatBoost split_type: {split_type}")
        flat_feature_index = int(
            split.get("flat_feature_index", split.get("float_feature_index", -1))
        )
        if flat_feature_index < 0:
            raise ValueError(f"missing feature index in split: {split}")
        feature_index.append(flat_feature_index)
        threshold.append(fp32_scalar(split["border"]))
        default_name = split.get(
            "nan_value_treatment",
            feature_nan_mode.get(flat_feature_index, "AsFalse"),
        )
        default_bin.append(nan_default_bin(default_name))

    raw_leaf_values = tree.get("leaf_values", [])
    expected_leaves = 1 << depth
    if len(raw_leaf_values) != expected_leaves:
        raise ValueError(
            f"CatBoost oblivious tree depth={depth} has {len(raw_leaf_values)} leaves, "
            f"expected {expected_leaves}"
        )
    leaf_value = [fp32_scalar(scale * scalar_leaf_value(v)) for v in raw_leaf_values]
    return {
        "feature_index": feature_index,
        "threshold": threshold,
        "default_bin": default_bin,
        "leaf_value": leaf_value,
        "depth": int(depth),
        "leaf_count": int(expected_leaves),
    }


def pack_model(
    model,
    feature_names: List[str],
    schema: str,
    args: argparse.Namespace,
    raw_parts: Dict,
    train_data: Dict[str, torch.Tensor],
    artifact_prefix: Optional[Path],
) -> Dict:
    dump = read_catboost_dump(model, args, artifact_prefix)
    scale, bias = catboost_scale_and_bias(dump)
    feature_nan_mode = feature_nan_modes(dump)
    trees = [
        pack_catboost_tree(tree, feature_nan_mode, scale)
        for tree in dump.get("oblivious_trees", [])
    ]
    depths = [int(tree["depth"]) for tree in trees]
    return {
        "model_type": "balanced_regression_tree",
        "tree_library": "catboost",
        "balanced_tree_kind": "symmetric_oblivious",
        "feature_schema": schema,
        "feature_names": feature_names,
        "input_dim": len(feature_names),
        "parameter_dtype": "float32",
        "compact_values_quantized_to_float32": True,
        "runtime_dtype": "float32",
        "input_dtype": FEATURE_INPUT_DTYPE,
        "output_dtype": "bfloat16",
        "target": "dense_l2_over_sparse_l2",
        "objective": "weighted_gain_l2_equivalent_to_compensated_l2_mse",
        "comparison": ">",
        "leaf_values_include_shrinkage": True,
        "initial_score": fp32_scalar(bias),
        "catboost_scale": float(scale),
        "catboost_bias": float(bias),
        "max_layer_id": int(args.max_layer_id),
        "tree_count": len(trees),
        "max_depth": max(depths) if depths else 0,
        "trees": trees,
        "catboost_params": catboost_params(args),
        "num_boost_round": int(args.num_boost_round),
        "train_tokens": int(raw_parts["tokens"]),
        "train_rows_after_sampling": int(train_data["features"].shape[0]),
        "train_dumps": int(raw_parts["dumps"]),
    }


def train_layer_payload(
    layer: int,
    layer_data: Dict[str, torch.Tensor],
    layer_parts: Dict,
    args: argparse.Namespace,
) -> Dict:
    print(
        f"training layer={layer} balanced_regression_tree rows={layer_data['features'].shape[0]}",
        flush=True,
    )
    model = train_model(layer_data, FEATURE_NAMES, args)
    payload = pack_model(
        model,
        FEATURE_NAMES,
        FEATURE_SCHEMA,
        args,
        layer_parts,
        layer_data,
        args.out_dir / f"layer_{layer:02d}_model",
    )
    del model
    return payload


def build_tree_payload(args: argparse.Namespace):
    args.model_fit_seconds = []
    args.model_final_weighted_mse = []
    per_layer_parts = collect_training_parts(args)

    coeff_payload = {
        "model_type": "balanced_regression_tree",
        "tree_library": "catboost",
        "balanced_tree_kind": "symmetric_oblivious",
        "schema": FEATURE_SCHEMA,
        "feature_names": FEATURE_NAMES,
        "sparse_layers": args.layers,
        "coverage_tau": args.tau,
        "tree_config": {
            "num_boost_round": int(args.num_boost_round),
            "learning_rate": float(args.learning_rate),
            "depth": int(args.depth),
            "l2_leaf_reg": float(args.l2_leaf_reg),
            "random_strength": float(args.random_strength),
            "feature_fraction": float(args.feature_fraction),
            "bootstrap_type": args.bootstrap_type,
            "subsample": float(args.subsample),
            "max_train_rows": args.max_train_rows,
            "tree_device": args.tree_device,
            "gpu_device_id": int(args.gpu_device_id),
            "catboost_threads": int(args.catboost_threads),
            "parameter_dtype": "float32",
            "runtime_dtype": "float32",
            "input_dtype": FEATURE_INPUT_DTYPE,
            "output_dtype": "bfloat16",
        },
        "train": {
            "fit_method": "catboost_symmetric_oblivious_regression_tree",
            "coeff_type": args.coeff_type,
            "objective": "weighted_gain_l2_equivalent_to_compensated_l2_mse",
            "train_scope": "all_available_dumps",
            "training_corpus": (
                None
                if args.collection_config is None
                else args.collection_config.get("training_corpus")
            ),
            "dynamic_budget_mode": (
                None
                if args.collection_config is None
                else args.collection_config.get("dynamic_budget_mode")
            ),
            "coverage_tau": args.tau,
            "collector_sparse_layers": (
                None
                if args.collection_config is None
                else args.collection_config.get("sparse_layers")
            ),
            "longbench_tasks": (
                None
                if args.collection_config is None
                else args.collection_config.get("tasks")
            ),
            "data_source": args.resolved_data_source,
            "dump_root": str(args.dump_root),
            "requested_layers": args.requested_layers,
            "layers": args.layers,
            "skipped_layers": args.skipped_layers,
            "threads": args.threads,
            "catboost_threads": args.catboost_threads,
            "interop_threads": args.interop_threads,
            "seed": int(args.seed),
        },
    }
    fit_info = dict(coeff_payload["train"])

    layers_payload = {}
    per_layer_train_tokens = {}
    per_layer_train_dumps = {}
    for layer in args.layers:
        layer_data = finalize_parts(
            per_layer_parts[layer],
            args.max_train_rows,
            args.seed + layer,
        )
        layers_payload[str(layer)] = train_layer_payload(
            layer,
            layer_data,
            per_layer_parts[layer],
            args,
        )
        per_layer_train_tokens[str(layer)] = int(per_layer_parts[layer]["tokens"])
        per_layer_train_dumps[str(layer)] = int(per_layer_parts[layer]["dumps"])
        del layer_data
        gc.collect()
    coeff_payload["layers"] = layers_payload
    coeff_payload["train"]["per_layer_train_tokens"] = per_layer_train_tokens
    coeff_payload["train"]["per_layer_train_dumps"] = per_layer_train_dumps
    fit_info["per_layer_train_tokens"] = per_layer_train_tokens
    fit_info["per_layer_train_dumps"] = per_layer_train_dumps

    record_training_timing(coeff_payload, fit_info, args)
    return coeff_payload, fit_info


def main() -> None:
    args = parse_args()
    configure_threads(args)
    seed_everything(args.seed)
    if args.check_tree_device:
        check_tree_device(args)
        return
    configure_training_scope(args)
    args.resolved_data_source = resolve_training_source(args)
    print(
        f"data_source={args.resolved_data_source} dump_root={args.dump_root} "
        f"layers={args.layers} "
        f"tau={args.tau} skipped_layers={args.skipped_layers}",
        flush=True,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    coeff_payload, fit_info = build_tree_payload(args)

    coeff_path = args.out_dir / "gqa_gain_coefficients.json"
    with coeff_path.open("w", encoding="utf-8") as f:
        json.dump(coeff_payload, f, ensure_ascii=False, indent=2)

    info_path = args.out_dir / "fit_info.json"
    with info_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                **fit_info,
                "dump_root": str(args.dump_root),
                "out_dir": str(args.out_dir),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"wrote {coeff_path}", flush=True)
    print(f"wrote {info_path}", flush=True)


if __name__ == "__main__":
    main()
