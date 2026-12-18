"""PushObj arena geometry, multi-shape rigid-body pose/keypoint transforms, and error metrics.

Built on top of `stable-worldmodel` (`swm/PushT-v1`) physics environment.
Coordinate convention (matching `stable_worldmodel.envs.pusht.env.PushT`):
  - World coordinates span a 512 x 512 pymunk plane with +x right and +y down.
  - Rendered frames are 224 x 224 RGB images (1 px = 512 / 224 world units).
  - Simulator state is 7-D: [pusher_x, pusher_y, block_origin_x, block_origin_y, block_angle_rad, vel_x, vel_y].
  - Normalized VLM pose uses [0, 1] coordinates (divided by 512) for pusher and block center of mass,
    and degrees for block orientation.
"""
from __future__ import annotations

from functools import cache
from typing import Any

import gymnasium as gym
import numpy as np
import pymunk

import stable_worldmodel as swm  # noqa: F401  registers `swm/PushT-v1`

WORLD_SIZE = 512.0
IMAGE_SIZE = 224.0

# Four canonical local keypoints on each block shape (at default block scale = 30).
# For rotationally symmetric shapes, these 4 points permute under symmetry rotations.
LOCAL_KEYPOINTS: dict[str, list[tuple[float, float]]] = {
    "L": [(15, 60), (60, -15), (0, -30), (30, 0)],
    "T": [(-60, 15), (60, 15), (0, 120), (0, 0)],
    "Z": [(45, 30), (-45, -30), (-15, 30), (15, -30)],
    "square": [(-30, -30), (-30, 30), (30, 30), (30, -30)],
    "I": [(0, -60), (0, 60), (-15, 0), (15, 0)],
    "small_tee": [(-45, 15), (45, 15), (0, 60), (0, 0)],
    "+": [(45, 0), (-45, 0), (0, 45), (0, -45)],
}


def symmetric_angle_diff(a: Any, b: Any, symmetry: float = 2 * np.pi) -> Any:
    """Absolute angle difference folded by a rotational symmetry period (radians, elementwise)."""
    angle_diff = np.abs(a - b) % symmetry
    return np.minimum(angle_diff, symmetry - angle_diff)


@cache
def shape_id(shape: str) -> int:
    """Return the integer index of `shape` in `PushT.shapes` (`variation_space['block.shape']`)."""
    return gym.make("swm/PushT-v1").unwrapped.shapes.index(shape)


def make_env(shape: str) -> Any:
    """Instantiate an unwrapped `swm/PushT-v1` environment fixed to `shape`."""
    env = gym.make("swm/PushT-v1", init_value={"block.shape": shape_id(shape)}).unwrapped
    env.reset(seed=0)
    return env


@cache
def shape_geometry(shape: str) -> dict[str, Any]:
    """Extract axis-aligned rectangular parts, local center of gravity, pusher radius, arena bounds, and symmetry period."""
    env = make_env(shape)
    return {**env_geometry(env), "symmetry_angle": env.shape_symmetry_angles.get(shape)}


def env_geometry(env: Any) -> dict[str, Any]:
    """Read block polygon rectangles, center of gravity, pusher radius, and inner wall bounds from a PushT env."""
    walls = [s for s in env.space.static_body.shapes if isinstance(s, pymunk.Segment)]
    endpoints = np.array([c for s in walls for c in (tuple(s.a), tuple(s.b))])
    radii = {s.radius for s in walls}
    if len(walls) != 4 or len(radii) != 1:
        raise ValueError(f"Expected 4 uniform arena wall segments; got {len(walls)} segments with radii {radii}")
    wall_r = radii.pop()
    arena = (float(endpoints.min() + wall_r), float(endpoints.max() - wall_r))

    parts: list[tuple[float, float, float, float]] = []
    for poly in env.block.shapes:
        v = np.array([tuple(p) for p in poly.get_vertices()])
        x0, x1, y0, y1 = v[:, 0].min(), v[:, 0].max(), v[:, 1].min(), v[:, 1].max()
        if len(v) != 4 or not all(x in (x0, x1) and y in (y0, y1) for x, y in v):
            raise ValueError(f"Block component is not an axis-aligned rectangle: {v.tolist()}")
        parts.append((float(x0), float(x1), float(y0), float(y1)))

    (pusher_shape,) = env.agent.shapes
    return {
        "parts": sorted(parts),
        "center": np.array(tuple(env.block.center_of_gravity)),
        "pusher_radius": float(pusher_shape.radius),
        "arena": arena,
    }


def rotate_points(angle: Any, points: Any) -> np.ndarray:
    """Rotate 2D point(s) `(..., 2)` around the origin by `angle` (radians) with NumPy broadcasting."""
    c, s = np.cos(angle), np.sin(angle)
    pts = np.asarray(points, dtype=np.float64)
    return np.stack([c * pts[..., 0] - s * pts[..., 1], s * pts[..., 0] + c * pts[..., 1]], axis=-1)


def pusher_block_distance(geom: dict[str, Any], states: Any) -> np.ndarray:
    """Euclidean distance in world units from the pusher center to the nearest point on the block."""
    st = np.asarray(states, dtype=np.float64)
    local_pos = rotate_points(-st[:, 4], st[:, 0:2] - st[:, 2:4])
    nearest = np.full(len(st), np.inf)
    for x0, x1, y0, y1 in geom["parts"]:
        dx = np.maximum.reduce([x0 - local_pos[:, 0], np.zeros(len(st)), local_pos[:, 0] - x1])
        dy = np.maximum.reduce([y0 - local_pos[:, 1], np.zeros(len(st)), local_pos[:, 1] - y1])
        nearest = np.minimum(nearest, np.hypot(dx, dy))
    return nearest


def is_pusher_contacting_block(shape: str, states: Any, margin: float = 1.0) -> np.ndarray:
    """Check whether the circular pusher is within `pusher_radius + margin` of the block `(N, 7) -> (N,)`."""
    geom = shape_geometry(shape)
    return pusher_block_distance(geom, states) <= geom["pusher_radius"] + margin


def block_world_corners(geom: dict[str, Any], states: Any) -> np.ndarray:
    """World coordinates of all rectangular component corners of the block `(N, >=5) -> (N, num_corners, 2)`."""
    st = np.asarray(states, dtype=np.float64)
    local_corners = np.array([(x, y) for x0, x1, y0, y1 in geom["parts"] for x in (x0, x1) for y in (y0, y1)])
    return st[:, None, 2:4] + rotate_points(st[:, 4:5], local_corners)


def is_out_of_bounds(shape: str, states: Any, tolerance: float = 5.0) -> np.ndarray:
    """Return boolean mask `(N,)` indicating if pusher center or any block corner crosses inner walls by > `tolerance`."""
    st = np.asarray(states, dtype=np.float64)
    geom = shape_geometry(shape)
    lo, hi = geom["arena"][0] - tolerance, geom["arena"][1] + tolerance
    corners = block_world_corners(geom, st)
    pusher = st[:, 0:2]
    return ((pusher < lo) | (pusher > hi)).any(axis=-1) | ((corners < lo) | (corners > hi)).any(axis=(-1, -2))


def wall_clearance(geom: dict[str, Any], states: Any) -> np.ndarray:
    """Minimum signed distance in world units from any block corner to the inner arena walls (negative if outside)."""
    corners = block_world_corners(geom, states)
    return np.minimum(corners - geom["arena"][0], geom["arena"][1] - corners).min(axis=(-1, -2))


def is_near_wall(geom: dict[str, Any], states: Any, threshold: float = 5.0) -> np.ndarray:
    """Return boolean mask `(N,)` where any block corner is closer than `threshold` world units to an inner wall."""
    return wall_clearance(geom, states) < threshold


def state_to_pose(shape: str, state: Any) -> np.ndarray:
    """Convert simulator state `(..., 7)` to world pose `(..., 5)`: `[pusher_x, pusher_y, block_cx, block_cy, angle_rad]`."""
    st = np.asarray(state, dtype=np.float64)
    center = st[..., 2:4] + rotate_points(st[..., 4], shape_geometry(shape)["center"])
    return np.concatenate([st[..., 0:2], center, st[..., 4:5]], axis=-1)


def pose_to_state(shape: str, pose: Any) -> np.ndarray:
    """Convert world pose `(..., 5)` back to 7-D simulator state `(..., 7)` with zero velocity."""
    p = np.asarray(pose, dtype=np.float64)
    origin = p[..., 2:4] - rotate_points(p[..., 4], shape_geometry(shape)["center"])
    return np.concatenate([p[..., 0:2], origin, p[..., 4:5], np.zeros(p.shape[:-1] + (2,))], axis=-1)


def state_to_keypoints(shape: str, state: Any, extra_angle: float = 0.0) -> np.ndarray:
    """Convert simulator state `(..., 7)` to 5 world keypoints `(..., 5, 2)`: index 0 is pusher, 1..4 are block points."""
    st = np.asarray(state, dtype=np.float64)
    pts = rotate_points(extra_angle, np.asarray(LOCAL_KEYPOINTS[shape], dtype=np.float64))
    block_pts = st[..., None, 2:4] + rotate_points(st[..., 4:5], pts)
    return np.concatenate([st[..., None, 0:2], block_pts], axis=-2)


def pose_to_keypoints(anchor_pose: Any, anchor_keypoints: Any, predicted_pose: Any) -> np.ndarray:
    """Apply the rigid-body transform from `anchor_pose` to `predicted_pose` onto `anchor_keypoints[1:]`."""
    pred = np.asarray(predicted_pose, dtype=np.float64)
    anc_p = np.asarray(anchor_pose, dtype=np.float64)
    anc_kp = np.asarray(anchor_keypoints, dtype=np.float64)
    offset = anc_kp[1:] - anc_p[2:4]
    block_pts = pred[..., None, 2:4] + rotate_points(pred[..., 4:5] - anc_p[4], offset)
    return np.concatenate([pred[..., None, 0:2], block_pts], axis=-2)


def keypoint_error(shape: str, predicted_keypoints: Any, true_states: Any) -> np.ndarray:
    """Symmetry-aware per-keypoint Euclidean error `(..., 5)` in 224x224 image pixels."""
    pred = np.asarray(predicted_keypoints, dtype=np.float64)
    sym = shape_geometry(shape)["symmetry_angle"]
    angles = [0.0] if sym is None else [k * sym for k in range(int(round(2 * np.pi / sym)))]
    candidates = np.stack(
        [np.linalg.norm(pred - state_to_keypoints(shape, true_states, ang), axis=-1) for ang in angles]
    )
    best_sym = np.argmin(candidates[..., 1:].mean(axis=-1), axis=0)
    return np.take_along_axis(candidates, best_sym[None, ..., None], axis=0)[0] * (IMAGE_SIZE / WORLD_SIZE)


def pose_error(shape: str, predicted_poses: Any, true_states: Any) -> dict[str, np.ndarray]:
    """Compute pusher distance (224-px), block center distance (224-px), and symmetry-folded angle error (deg)."""
    gt_pose = state_to_pose(shape, true_states)
    scale = IMAGE_SIZE / WORLD_SIZE
    pred = np.asarray(predicted_poses, dtype=np.float64)
    sym = shape_geometry(shape)["symmetry_angle"] or (2 * np.pi)
    return {
        "pusher_px": np.linalg.norm(pred[..., 0:2] - gt_pose[..., 0:2], axis=-1) * scale,
        "block_center_px": np.linalg.norm(pred[..., 2:4] - gt_pose[..., 2:4], axis=-1) * scale,
        "block_angle_deg": np.degrees(symmetric_angle_diff(pred[..., 4], gt_pose[..., 4], sym)),
    }
