"""Forecasting practice prompt builders, image encoders, and pose/keypoint parsers for PREP."""
from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from pushobj_protocol import geometry as G

OUTPUT_MODES = ("keypoints", "pose")
PROMPT_STYLES = ("detailed", "concise")

ACK_INSTRUCTION = "这一条只要回复「收到」。"

SCENE_DESCRIPTION_DETAILED = """## 场景
俯视的二维平面，白色地面，四周有浅灰色的墙。画面里有一个蓝色圆形推杆和一个灰色物块。地面中央还画着一个绿色图案，形状和物块一样、位置和朝向固定不变，只是地上的图案，不参与碰撞。推杆由动作控制，碰到物块会推动它，只能推、不能拉；物块被推动后会在平面上滑动、转动，物块碰墙也会被挡住。每一题的物块形状可能不同。

坐标一律是 0 到 1 的归一化值，原点在画面左上角，横坐标向右、纵坐标向下，和图片上看到的方向一致。

## 动作
每个动作是二维的 [横, 纵]，取值在 -1 到 1 之间。它指定推杆这一步要去的目标点：目标 = 推杆当前位置 + 动作 × 0.195（也就是动作 1 对应画面宽度的约五分之一）。推杆由一个带阻尼的弹簧控制器拉向目标，每一步只控制 0.1 秒，不一定能走到目标；推杆有惯性。动作按时间顺序给出，每 5 个动作是一个合并步，25 个动作一共 5 个合并步。"""

FORMAT_INSTRUCTIONS: dict[str, str] = {
    "keypoints": """## 每一题给你的
- 历史：前两个合并步结束时的画面和关键点坐标（更早的在前），以及这期间已经执行的 10 个动作。
- 当前画面。
- 5 个关键点的当前坐标：编号 0 是推杆中心，编号 1 到 4 是固定在物块上的 4 个点，跟着物块一起移动和转动。
- 接下来要执行的 25 个动作。

## 你要给的
第 1 到第 5 个合并步结束时，5 个关键点的坐标。不要调用任何工具，直接在回答末尾给出一个 JSON：
{"预测": [[[横, 纵], …共 5 个点], …共 5 步]}
按步写：先写第 1 步全部 5 个点，再写第 2 步，一直到第 5 步。第 i 步里的第 j 个坐标对应编号 j 的关键点。""",
    "pose": """## 每一题给你的
- 历史：前两个合并步结束时的画面和位姿（更早的在前），以及这期间已经执行的 10 个动作。
- 当前画面。
- 当前位姿：推杆中心坐标；物块中心坐标；物块角度（度）。物块角度增大时，物块在画面上顺时针转；角度不用取模，转过一整圈就继续往上加或往下减。
- 接下来要执行的 25 个动作。

## 你要给的
第 1 到第 5 个合并步结束时的位姿。不要调用任何工具，直接在回答末尾给出一个 JSON：
{"预测": [{"推杆": [横, 纵], "物块": [横, 纵, 角度]}, …共 5 步]}
按步写，第 i 项是第 i 个合并步结束时的位姿。物块的中心和角度沿用题目里给的定义，角度接着当前角度连续地写。""",
}

SCENE_DESCRIPTION_CONCISE = """## 场景
俯视画面。蓝色圆形是推杆，灰色的是物块，地面中央画着一个绿色图案。每一题的物块形状可能不同。

坐标一律是 0 到 1 的归一化值，原点在画面左上角，横坐标向右、纵坐标向下，和图片上看到的方向一致。

## 动作
每个动作是二维的 [横, 纵]，按时间顺序给出，每 5 个动作是一个合并步，25 个动作一共 5 个合并步。动作会产生什么效果，请从每题的真实结果里自己总结。"""

VELOCITY_LINE = "- 推杆的当前速度：每秒移动的归一化距离，[横, 纵]。\n"


def _normalize_mode(output_mode: str) -> str:
    alias = {"位姿": "pose", "关键点": "keypoints"}
    mode = alias.get(output_mode, output_mode)
    if mode not in OUTPUT_MODES:
        raise ValueError(f"output_mode must be one of {OUTPUT_MODES}, got {output_mode!r}")
    return mode


def _build_concise_format_section(output_mode: str, include_pusher_velocity: bool) -> str:
    mode = _normalize_mode(output_mode)
    vel_line = VELOCITY_LINE if include_pusher_velocity else ""
    if mode == "keypoints":
        given = (
            "- 历史：前两个合并步结束时的画面和关键点坐标（更早的在前），以及这期间已经执行的 10 个动作；开局时可能没有历史。\n"
            "- 当前画面。\n- 5 个关键点的当前坐标：编号 0 是推杆中心，编号 1 到 4 是固定在物块上的 4 个点。\n"
            f"{vel_line}- 接下来要执行的 25 个动作。"
        )
    else:
        given = (
            "- 历史：前两个合并步结束时的画面和位姿（更早的在前），以及这期间已经执行的 10 个动作；开局时可能没有历史。\n"
            "- 当前画面。\n- 当前位姿：推杆中心坐标；物块中心坐标；物块角度（度）。物块角度增大时，物块在画面上顺时针转；"
            "角度不用取模，转过一整圈就继续往上加或往下减。\n"
            f"{vel_line}- 接下来要执行的 25 个动作。"
        )
    base = FORMAT_INSTRUCTIONS[mode]
    return "## 每一题给你的\n" + given + base[base.index("\n\n## 你要给的") :]


def build_task_instructions(
    output_mode: str = "pose",
    closed_loop: bool = True,
    prompt_style: str = "concise",
    include_pusher_velocity: bool = True,
) -> str:
    """Build Turn-0 forecasting world-model system/task instructions."""
    mode = _normalize_mode(output_mode)
    style = {"旧": "detailed", "精简": "concise"}.get(prompt_style, prompt_style)
    if style not in PROMPT_STYLES:
        raise ValueError(f"prompt_style must be one of {PROMPT_STYLES}, got {prompt_style!r}")

    tail = (
        "\n\n## 之后\n之后会一题一题地给你。每题你先作答；作答后会给你这一题的真实结果、你每一步的误差和 5 个合并步结束时的真实画面，"
        "请从中总结规律，用到后面的题上。"
        if closed_loop
        else "\n\n之后每次会给你一道题，你只要按格式回答这一道。"
    )
    if style == "detailed":
        if include_pusher_velocity:
            raise ValueError("Detailed prompt style does not include explicit pusher velocity; use 'concise'.")
        scene_text, fmt_text = SCENE_DESCRIPTION_DETAILED, FORMAT_INSTRUCTIONS[mode]
    else:
        scene_text, fmt_text = SCENE_DESCRIPTION_CONCISE, _build_concise_format_section(mode, include_pusher_velocity)

    return (
        "# 任务：推物块场景的世界模型\n\n"
        "你是一个世界模型：给定当前画面、当前状态和一串动作，预测执行这串动作后场景会变成什么样。\n\n"
        f"{scene_text}\n\n{fmt_text}{tail}"
    )


def encode_image_block(image: str | Path | np.ndarray) -> dict[str, Any]:
    """Encode a PNG file path or `(H, W, 3)` uint8 RGB array into an Anthropic Messages API image block."""
    if isinstance(image, (str, Path)):
        raw_bytes = Path(image).read_bytes()
    else:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(np.asarray(image, dtype=np.uint8)).save(buf, format="PNG")
        raw_bytes = buf.getvalue()
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.b64encode(raw_bytes).decode("ascii"),
        },
    }


def problem_observation_frames(problem_dir: str | Path, problem: dict[str, Any]) -> list[Path]:
    """Return ordered history and current frame paths (`step_m2.png`, `step_m1.png`, `step_0.png`)."""
    num_hist = len(problem.get("history_states", []))
    base = Path(problem_dir)
    return [base / (f"step_m{-k}.png" if k < 0 else f"step_{k}.png") for k in range(-num_hist, 1)]


def normalize_coords(values: Any) -> list[Any]:
    """Normalize world coordinates `[0, 512]` to `[0, 1]` rounded to 4 decimals."""
    return np.round(np.asarray(values, dtype=np.float64) / G.WORLD_SIZE, 4).tolist()


def format_state_values(values: Any, output_mode: str = "pose", velocity: Any = None) -> str:
    """Format world-coordinate pose `(5,)` or keypoints `(5, 2)` (plus optional velocity) into prompt text."""
    mode = _normalize_mode(output_mode)
    if mode == "keypoints":
        text = "关键点：" + "；".join(f"{j}（{x:.4f}，{y:.4f}）" for j, (x, y) in enumerate(normalize_coords(values)))
    else:
        p = np.asarray(values, dtype=np.float64)
        text = (
            f"推杆中心（{p[0] / G.WORLD_SIZE:.4f}，{p[1] / G.WORLD_SIZE:.4f}）；"
            f"物块中心（{p[2] / G.WORLD_SIZE:.4f}，{p[3] / G.WORLD_SIZE:.4f}）；"
            f"物块角度 {np.degrees(p[4]):.1f} 度"
        )
    if velocity is not None:
        text += f"；推杆速度（{velocity[0] / G.WORLD_SIZE:.4f}，{velocity[1] / G.WORLD_SIZE:.4f}）"
    return text


def state_to_representation(shape: str, state: Any, output_mode: str = "pose") -> np.ndarray:
    """Convert 7-D simulator state to either 5-D world pose or `(5, 2)` world keypoints."""
    mode = _normalize_mode(output_mode)
    st = np.asarray(state)
    return G.state_to_keypoints(shape, st) if mode == "keypoints" else G.state_to_pose(shape, st)


def build_forecast_query(
    order_index: int,
    problem: dict[str, Any],
    frame_paths: list[str | Path | np.ndarray],
    output_mode: str = "pose",
    include_pusher_velocity: bool = False,
    precomputed_values: list[tuple[Any, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Construct the multimodal user content blocks for a 5-merged-step forecasting practice problem."""
    mode = _normalize_mode(output_mode)
    actions_json = json.dumps(np.round(np.asarray(problem["actions"]), 4).tolist())
    if precomputed_values is None:
        all_states = [*problem.get("history_states", []), problem["states"][0]]
        precomputed_values = [
            (state_to_representation(problem["shape"], s, mode), np.asarray(s)[5:7] if include_pusher_velocity else None)
            for s in all_states
        ]
    num_hist = len(precomputed_values) - 1
    if len(frame_paths) != num_hist + 1:
        raise ValueError(f"Expected {num_hist + 1} frames ({num_hist} history + 1 current), got {len(frame_paths)}")

    content: list[dict[str, Any]] = [{"type": "text", "text": f"第 {order_index} 题。"}]
    for k in range(num_hist):
        state_str = format_state_values(precomputed_values[k][0], mode, precomputed_values[k][1])
        content += [
            {"type": "text", "text": f"历史第 {k + 1} 张画面（当前之前 {num_hist - k} 个合并步）：{state_str}"},
            encode_image_block(frame_paths[k]),
        ]
    if num_hist:
        hist_act_json = json.dumps(np.round(np.asarray(problem["history_actions"]), 4).tolist())
        content.append({"type": "text", "text": f"这期间已经执行的动作：{hist_act_json}"})

    curr_str = format_state_values(precomputed_values[-1][0], mode, precomputed_values[-1][1])
    content += [
        {"type": "text", "text": f"当前画面：{curr_str}"},
        encode_image_block(frame_paths[-1]),
        {"type": "text", "text": f"接下来要执行的 25 个动作：{actions_json}"},
    ]
    return content


def merged_step_slice(problem: dict[str, Any], step_array: Any) -> np.ndarray:
    """Subsample a 26-step trajectory `(t = 0..25)` at the end of each 5-action merged step `(t = 5, 10, 15, 20, 25)`."""
    stride = int(problem["action_block"])
    return np.asarray(step_array)[stride::stride]


def ground_truth_targets(problem: dict[str, Any], output_mode: str = "pose") -> np.ndarray:
    """Return ground-truth world poses `(5, 5)` (continuous unwrapped angle in rad) or keypoints `(5, 5, 2)`."""
    mode = _normalize_mode(output_mode)
    if mode == "keypoints":
        return G.state_to_keypoints(problem["shape"], merged_step_slice(problem, problem["states"]))
    poses = G.state_to_pose(problem["shape"], np.asarray(problem["states"]))
    poses[:, 4] = np.unwrap(poses[:, 4])
    return merged_step_slice(problem, poses)


def format_prediction_json(prediction_world: np.ndarray, output_mode: str = "pose") -> str:
    """Format world-coordinate poses or keypoints into the target JSON string shown in feedback."""
    mode = _normalize_mode(output_mode)
    if mode == "keypoints":
        return json.dumps({"预测": normalize_coords(prediction_world)}, ensure_ascii=False)
    return json.dumps(
        {
            "预测": [
                {"推杆": normalize_coords(p[0:2]), "物块": normalize_coords(p[2:4]) + [round(float(np.degrees(p[4])), 1)]}
                for p in prediction_world
            ]
        },
        ensure_ascii=False,
    )


def parse_forecast_response(text: str, output_mode: str = "pose") -> np.ndarray:
    """Extract the last `{"预测": ...}` JSON object from VLM output and convert to world units & radians."""
    mode = _normalize_mode(output_mode)
    matches = [m.start() for m in re.finditer(r'\{\s*"预测"', text)]
    if not matches:
        raise ValueError('No {"预测": ...} JSON block found in model response.')
    payload, _ = json.JSONDecoder().raw_decode(text[matches[-1] :])
    pred = payload["预测"]
    if mode == "keypoints":
        arr = np.asarray(pred, dtype=np.float64)
        if arr.shape != (5, 5, 2):
            raise ValueError(f"Expected keypoint prediction shape (5, 5, 2), got {arr.shape}")
        return arr * G.WORLD_SIZE
    if len(pred) != 5:
        raise ValueError(f"Expected 5 predicted merged steps, got {len(pred)}")
    arr = np.array([list(p["推杆"]) + list(p["物块"]) for p in pred], dtype=np.float64)
    if arr.shape != (5, 5):
        raise ValueError(f"Expected pose prediction shape (5, 5), got {arr.shape}")
    arr[:, :4] *= G.WORLD_SIZE
    arr[:, 4] = np.radians(arr[:, 4])
    return arr


def compute_forecast_errors(
    problem: dict[str, Any],
    prediction_world: np.ndarray,
    output_mode: str = "pose",
) -> dict[str, np.ndarray]:
    """Compute per-merged-step forecast errors in 224x224 pixels and degrees."""
    mode = _normalize_mode(output_mode)
    shape = problem["shape"]
    true_states = merged_step_slice(problem, problem["states"])
    if mode == "keypoints":
        return {"keypoints_px": G.keypoint_error(shape, prediction_world, true_states)}
    anchor_state = np.asarray(problem["states"][0])
    derived_kp = G.pose_to_keypoints(
        G.state_to_pose(shape, anchor_state),
        G.state_to_keypoints(shape, anchor_state),
        prediction_world,
    )
    return {
        **G.pose_error(shape, prediction_world, true_states),
        "keypoints_px": G.keypoint_error(shape, derived_kp, true_states),
    }


def build_outcome_feedback(
    order_index: int,
    problem: dict[str, Any],
    problem_dir: str | Path,
    prediction_world: np.ndarray | None,
    output_mode: str = "pose",
) -> list[dict[str, Any]]:
    """Construct the outcome feedback turn (ground-truth JSON, per-step errors, and 5 rendered outcome frames)."""
    mode = _normalize_mode(output_mode)
    gt = ground_truth_targets(problem, mode)
    if prediction_world is None:
        err_text = "你的回答没能按格式读出，这一题不计误差。"
    else:
        errs = compute_forecast_errors(problem, prediction_world, mode)
        if mode == "keypoints":
            err_text = "每一步 5 个关键点的平均误差（224 像素的画面上，单位像素）：" + "，".join(
                f"第 {i} 步 {v:.1f}" for i, v in enumerate(errs["keypoints_px"].mean(axis=-1), 1)
            )
        else:
            err_text = "每一步的误差（224 像素的画面上，距离单位像素，角度单位度）：" + "；".join(
                f"第 {i} 步 推杆 {a:.1f}、物块中心 {b:.1f}、物块角度 {c:.1f}"
                for i, (a, b, c) in enumerate(
                    zip(errs["pusher_px"], errs["block_center_px"], errs["block_angle_deg"]), 1
                )
            )
    summary_text = (
        f"第 {order_index} 题的真实结果：{format_prediction_json(gt, mode)}\n"
        f"{err_text}\n"
        "下面依次是第 1 到第 5 个合并步结束时的真实画面。"
    )
    base = Path(problem_dir)
    return (
        [{"type": "text", "text": summary_text}]
        + [encode_image_block(base / f"step_{k}.png") for k in range(1, 6)]
        + [{"type": "text", "text": ACK_INSTRUCTION}]
    )
