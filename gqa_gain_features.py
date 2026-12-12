import json
from pathlib import Path
from typing import Dict, Tuple

import torch


FEATURE_SCHEMA = "gqa8_base_log_sqrt_active_inv_v1"
FEATURE_NAMES = (
    ["bias", "inv_sqrt_head_fraction", "context_relative_sq", "distance_to_context_end"]
    + [f"active_head_{i:02d}" for i in range(8)]
    + [f"dyn_prefix_log1p_count_head_{i:02d}" for i in range(8)]
    + [f"dyn_prefix_sqrt_count_head_{i:02d}" for i in range(8)]
    + [f"current_active_inv_sqrt_head_fraction_head_{i:02d}" for i in range(8)]
)


def layer_dir(root: Path, layer: int) -> Path:
    return root / f"layer_{layer:02d}"


def load_manifest(dump_dir: Path) -> Dict[int, Dict]:
    manifest_path = dump_dir / "manifest.jsonl"
    rows: Dict[int, Dict] = {}
    if not manifest_path.exists():
        return rows
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[int(row["dump_index"])] = row
    return rows


def final_indices_from_dump(data: Dict) -> torch.Tensor:
    if "final_indices1_2d" in data and data["final_indices1_2d"] is not None:
        return data["final_indices1_2d"].to(torch.long)
    kv_index = data["kv_gather_index_2d"]
    if kv_index is None:
        raise ValueError("dump has neither final_indices1_2d nor kv_gather_index_2d")
    return kv_index.to(torch.long).T.contiguous()


def build_gqa8_features_from_dump(data: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
    final_indices = final_indices_from_dump(data)
    sequence_len = int(data["metadata"]["sequence_len"])
    kvhead = int(final_indices.shape[0])
    if kvhead != 8:
        raise ValueError(f"expected 8 KV heads, got {kvhead}")

    positions = data["positions"].to(torch.long)
    valid = (final_indices >= 0) & (final_indices < sequence_len)
    head_ids = torch.arange(kvhead, dtype=torch.long).view(kvhead, 1).expand_as(final_indices)
    head_mask_all = torch.zeros((sequence_len, kvhead), dtype=torch.bool)
    head_mask_all[final_indices[valid].to(torch.long), head_ids[valid]] = True

    head_mask = head_mask_all.index_select(0, positions).to(torch.float32)
    head_count = head_mask.sum(dim=1).clamp_min(1.0)
    inv_sqrt_head_fraction = torch.sqrt(torch.tensor(float(kvhead)) / head_count)

    position_ids = data.get("position_ids")
    if position_ids is not None and position_ids.numel() >= sequence_len:
        position_ids = position_ids.to(torch.long)
        context_position = position_ids.index_select(0, positions).to(torch.float32)
        context_relative = context_position / position_ids[:sequence_len].max().to(torch.float32).clamp_min(1.0)
    else:
        row_position = positions.to(torch.float32)
        context_relative = row_position / float(max(sequence_len - 1, 1))
    context_relative_sq = context_relative * context_relative
    distance_to_context_end = 1.0 - context_relative

    prefix_counts = head_mask_all.to(torch.float32).cumsum(dim=0)
    counts_at_position = prefix_counts.index_select(0, positions)
    prefix_log1p_count = torch.log1p(counts_at_position)
    prefix_sqrt_count = torch.sqrt(counts_at_position)
    current_active_inv_sqrt = head_mask * inv_sqrt_head_fraction.unsqueeze(1)

    base = torch.stack(
        [
            torch.ones_like(inv_sqrt_head_fraction),
            inv_sqrt_head_fraction,
            context_relative_sq,
            distance_to_context_end,
        ],
        dim=1,
    )
    features = torch.cat(
        [base, head_mask, prefix_log1p_count, prefix_sqrt_count, current_active_inv_sqrt],
        dim=1,
    ).to(torch.float32)
    return positions, features


def load_dump_example(path: Path, manifest: Dict[int, Dict]) -> Dict:
    data = torch.load(path, map_location="cpu")
    dump_index = int(data["metadata"]["dump_index"])
    meta = dict(manifest.get(dump_index, {}))
    positions, features = build_gqa8_features_from_dump(data)
    return {
        "dump_path": str(path),
        "dump_index": dump_index,
        "layer": int(data["metadata"]["layer"]),
        "task": meta.get("task", "unknown"),
        "sample_offset": int(meta.get("sample_offset", dump_index)),
        "example_index": int(meta.get("example_index", meta.get("sample_offset", dump_index))),
        "positions": positions,
        "features": features,
        "sparse_l2": data["selected_sparse_o_proj_l2"].to(torch.float32),
        "dense_l2": data["selected_dense_o_proj_l2"].to(torch.float32),
        "gained_l2": (
            None
            if "selected_gained_o_proj_l2" not in data
            else data["selected_gained_o_proj_l2"].to(torch.float32)
        ),
        "gain_dump": (
            None
            if "selected_o_proj_gain" not in data
            else data["selected_o_proj_gain"].to(torch.float32)
        ),
    }


