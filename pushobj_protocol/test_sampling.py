"""Difficulty-matched PushObj-5a evaluation episode selector (50 episodes x 7 shapes, seed=42).

Pre-sampled episode states and rendered 224x224 start/goal frames are bundled in
`pushobj_protocol/formal_pushobj_5a_episodes.json` and `formal_pushobj_5a_images.npz`.
To run episode selection from `pushobj_weak_test/<shape>/shard_0.lance` shards:
    python -m pushobj_protocol.test_sampling --output-dir outputs/sampled_5a --seed 42 --num-episodes 50
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import stable_worldmodel as swm

from . import geometry as G
from .geometry import symmetric_angle_diff

SHAPES = ["L", "T", "Z", "square", "I", "small_tee", "+"]
GOAL_OFFSET_STEPS = 25
FORMAL_DIFFICULTY_THRESHOLD = 0.3628
FORMAL_OBSTRUCTED_QUOTA = 5
TWO_METRICS = ("displacement", "rotation_deg")


def episode_col(dataset: Any) -> str:
    """Return the episode-index column name across Lance and HDF5 dataset formats."""
    names = set(dataset.column_names) | set(getattr(dataset, "_schema_names", ()))
    return "episode_idx" if "episode_idx" in names else "ep_idx"


def valid_start_indices(dataset: Any, goal_offset: int = GOAL_OFFSET_STEPS) -> np.ndarray:
    """Row indices that have at least `goal_offset` remaining steps in the same episode."""
    col_name = episode_col(dataset)
    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data("step_idx")
    ep_ids = np.unique(episode_idx)
    max_start = {ep_id: int(np.max(step_idx[episode_idx == ep_id]) + 1) - goal_offset - 1 for ep_id in ep_ids}
    max_per_row = np.array([max_start[ep_id] for ep_id in episode_idx])
    return np.nonzero(step_idx <= max_per_row)[0]


def random_starts(valid_indices: np.ndarray, num_eval: int, seed: int) -> np.ndarray:
    """Uniformly sample `num_eval` start row indices (sorted) from `valid_indices`."""
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(valid_indices), size=num_eval, replace=False)
    return np.sort(valid_indices[chosen])


def drop_out_of_bounds(
    dataset: Any,
    valid_indices: np.ndarray,
    shape: str,
    goal_offset: int = GOAL_OFFSET_STEPS,
) -> np.ndarray:
    """Keep start rows whose `start..start+goal_offset` frames never leave the arena."""
    col_name = episode_col(dataset)
    episodes = dataset.get_col_data(col_name)
    steps = dataset.get_col_data("step_idx")
    goal_rows = valid_indices + goal_offset
    if not (
        (episodes[goal_rows] == episodes[valid_indices]).all()
        and (steps[goal_rows] - steps[valid_indices] == goal_offset).all()
    ):
        raise ValueError("Dataset rows are not contiguous within episodes.")
    oob = G.is_out_of_bounds(shape, dataset.get_col_data("state"))
    cum = np.concatenate([[0], np.cumsum(oob)])
    keep = (cum[goal_rows + 1] - cum[valid_indices]) == 0
    return valid_indices[keep]


def pose_delta(shape: str, start_states: np.ndarray, end_states: np.ndarray) -> dict[str, np.ndarray]:
    """Compute block origin displacement (224-px), pusher displacement (224-px), and symmetry-folded rotation (deg)."""
    scale = G.IMAGE_SIZE / G.WORLD_SIZE
    sym = G.shape_geometry(shape)["symmetry_angle"] or (2 * np.pi)
    return {
        "displacement": np.linalg.norm(end_states[:, 2:4] - start_states[:, 2:4], axis=1) * scale,
        "pusher_disp": np.linalg.norm(end_states[:, 0:2] - start_states[:, 0:2], axis=1) * scale,
        "rotation_deg": np.degrees(symmetric_angle_diff(end_states[:, 4], start_states[:, 4], sym)),
    }


def pusher_displacement_angle(start_states: np.ndarray, end_states: np.ndarray, geom: dict[str, Any]) -> np.ndarray:
    """Angle (deg) between `pusher -> block_com` at start and `block_com_start -> block_com_goal`.

    0 deg means the pusher starts directly behind the block along the required push direction;
    180 deg means the pusher blocks the front of the required push direction.
    Segments with < 5 px block displacement are assigned NaN.
    """
    scale = G.IMAGE_SIZE / G.WORLD_SIZE
    com_start = start_states[:, 2:4] + G.rotate_points(start_states[:, 4], geom["center"])
    vec_push = (end_states[:, 2:4] + G.rotate_points(end_states[:, 4], geom["center"])) - com_start
    vec_from_pusher = com_start - start_states[:, 0:2]
    cos_val = np.sum(vec_from_pusher * vec_push, axis=1) / (
        np.linalg.norm(vec_from_pusher, axis=1) * np.linalg.norm(vec_push, axis=1) + 1e-9
    )
    return np.where(
        np.linalg.norm(vec_push, axis=1) * scale >= 5.0,
        np.degrees(np.arccos(np.clip(cos_val, -1.0, 1.0))),
        np.nan,
    )


def load_shape_candidates(shape: str, filter_out_of_bounds: bool = True) -> dict[str, Any]:
    """Load all valid 25-step candidate segments for `shape` from `pushobj_weak_test/<shape>/shard_0.lance`."""
    dataset = swm.data.load_dataset(f"pushobj_weak_test/{shape}/shard_0.lance", keys_to_cache=["state"])
    rows = valid_start_indices(dataset, GOAL_OFFSET_STEPS)
    if filter_out_of_bounds:
        rows = drop_out_of_bounds(dataset, rows, shape, GOAL_OFFSET_STEPS)
    states = dataset.get_col_data("state").astype(np.float64)
    start_st, end_st = states[rows], states[rows + GOAL_OFFSET_STEPS]
    geom = G.shape_geometry(shape)
    near_wall_cum = np.concatenate([[0], np.cumsum(G.is_near_wall(geom, states))])
    return {
        "rows": rows,
        "episodes": dataset.get_col_data(episode_col(dataset))[rows],
        "start_states": start_st,
        "end_states": end_st,
        "near_wall": (near_wall_cum[rows + GOAL_OFFSET_STEPS + 1] - near_wall_cum[rows]) > 0,
        "all_states": states,
        **pose_delta(shape, start_st, end_st),
        "obstruction_angle_deg": pusher_displacement_angle(start_st, end_st, geom),
    }


def filter_candidates(cands: dict[str, Any], mask: np.ndarray) -> dict[str, Any]:
    """Filter candidate dictionary entries by boolean `mask` (keeping `all_states` unindexed)."""
    return {k: (v if k == "all_states" else v[mask]) for k, v in cands.items()}


def load_episode_frames(shape: str, row_indices: Any, frame_offsets: list[int]) -> list[list[np.ndarray]]:
    """Decode RGB images at `row + offset` from `pushobj_weak_test/<shape>/shard_0.lance`."""
    pixels = swm.data.load_dataset(f"pushobj_weak_test/{shape}/shard_0.lance", keys_to_cache=[]).get_col_data("pixels")
    return [
        [np.asarray(Image.open(io.BytesIO(pixels[int(r) + k])).convert("RGB")) for k in frame_offsets]
        for r in row_indices
    ]


def compute_minmax_scale(all_cands: dict[str, dict[str, Any]], metrics: tuple[str, ...] = TWO_METRICS) -> np.ndarray:
    """Compute global `[min, max]` bounds across all 7 shapes for each difficulty metric."""
    return np.array(
        [[min(np.nanmin(c[k]) for c in all_cands.values()), max(np.nanmax(c[k]) for c in all_cands.values())] for k in metrics]
    )


def normalize_metrics(
    values: dict[str, np.ndarray],
    scale: np.ndarray,
    metrics: tuple[str, ...] = TWO_METRICS,
) -> np.ndarray:
    """Min-max normalize difficulty metrics to `(N, len(metrics))`, mapping NaN to 0."""
    return np.nan_to_num(
        np.stack([(values[k] - scale[j, 0]) / (scale[j, 1] - scale[j, 0]) for j, k in enumerate(metrics)], axis=1)
    )


def stratified_difficulty_match(
    all_cands: dict[str, dict[str, Any]],
    scale: np.ndarray,
    num_episodes: Any,
    seed: int,
    min_score: float | None = None,
    metrics: tuple[str, ...] = TWO_METRICS,
    strata: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Select difficulty-matched episodes across all 7 shapes with at most one segment per source trajectory."""
    if strata is None:
        strata = {s: np.zeros(len(c["rows"]), dtype=int) for s, c in all_cands.items()}
        quotas = {0: int(num_episodes)}
    else:
        quotas = dict(num_episodes)

    rng = np.random.default_rng(seed)
    eligible = {
        s: (
            np.ones(len(c["rows"]), dtype=bool)
            if min_score is None
            else normalize_metrics(c, scale, metrics).sum(axis=1) >= min_score
        )
        for s, c in all_cands.items()
    }

    templates: dict[int, np.ndarray] = {}
    for stratum_id, quota in quotas.items():
        pooled = np.concatenate(
            [normalize_metrics(c, scale, metrics)[eligible[s] & (strata[s] == stratum_id)] for s, c in all_cands.items()]
        )
        bins = np.array_split(np.argsort(pooled.sum(axis=1), kind="stable"), quota)
        templates[stratum_id] = pooled[[rng.choice(b) for b in bins]]

    selected: dict[str, np.ndarray] = {}
    for shape, cands in all_cands.items():
        pts = normalize_metrics(cands, scale, metrics)
        avail = eligible[shape].copy()
        picked: list[int] = []
        for stratum_id in quotas:
            for target_pt in rng.permutation(templates[stratum_id]):
                dists = np.where(avail & (strata[shape] == stratum_id), np.linalg.norm(pts - target_pt, axis=1), np.inf)
                idx = int(np.argmin(dists))
                picked.append(idx)
                avail &= cands["episodes"] != cands["episodes"][idx]
        selected[shape] = np.array(sorted(picked, key=lambda i: cands["rows"][i]))
    return selected


def build_obstructed_strata_pool(
    all_cands: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    """Filter out wall-squeezed and >150-deg obstructed segments, splitting 90..150 deg vs <=90 deg strata."""
    pool = {
        s: filter_candidates(c, (~c["near_wall"]) & (~(c["obstruction_angle_deg"] > 150.0)))
        for s, c in all_cands.items()
    }
    strata = {
        s: ((c["obstruction_angle_deg"] > 90.0) & (c["obstruction_angle_deg"] <= 150.0)).astype(int)
        for s, c in pool.items()
    }
    return pool, strata


def select_formal_5a_episodes(num_episodes: int = 50, seed: int = 42) -> dict[str, np.ndarray]:
    """Select the canonical PushObj-5a formal test set (`{shape: sorted_dataset_row_indices}`)."""
    all_cands = {s: load_shape_candidates(s) for s in SHAPES}
    scale = compute_minmax_scale(all_cands)
    pool, strata = build_obstructed_strata_pool(all_cands)
    quotas = {1: FORMAL_OBSTRUCTED_QUOTA, 0: num_episodes - FORMAL_OBSTRUCTED_QUOTA}
    chosen = stratified_difficulty_match(pool, scale, quotas, seed=seed, min_score=FORMAL_DIFFICULTY_THRESHOLD, strata=strata)
    return {s: pool[s]["rows"][chosen[s]] for s in SHAPES}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", required=True, help="Directory to write selected PushObj-5a row indices JSON.")
    ap.add_argument("--seed", type=int, default=42, help="Sampling RNG seed (paper default: 42).")
    ap.add_argument("--num-episodes", type=int, default=50, help="Episodes per shape (paper default: 50).")
    args = ap.parse_args()

    rows_by_shape = select_formal_5a_episodes(num_episodes=args.num_episodes, seed=args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "selected_pushobj_5a_rows.json"
    payload = {
        "seed": args.seed,
        "num_episodes_per_shape": args.num_episodes,
        "goal_offset_steps": GOAL_OFFSET_STEPS,
        "difficulty_threshold": FORMAL_DIFFICULTY_THRESHOLD,
        "obstructed_90_150_quota": FORMAL_OBSTRUCTED_QUOTA,
        "rows_by_shape": {s: rows.tolist() for s, rows in rows_by_shape.items()},
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {sum(len(v) for v in rows_by_shape.values())} formal PushObj-5a episode row indices to {out_path}")


if __name__ == "__main__":
    main()
