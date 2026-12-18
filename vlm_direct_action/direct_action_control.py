"""Direct goal-image VLM control prompt transitions, multimodal query builder, and 25-action JSON parser for PREP."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from pushobj_protocol import geometry as G
from . import prompts as P

NUM_ACTIONS = 25

# Task-transition prompt switching a frozen forecasting checkpoint into a visual + action-history controller.
TRANSITION_PROMPT_VISUAL_WITH_ACTIONS = """接下来换一种题：不再预测，改成由你控制推杆，把物块推到目标画面里的位置和朝向。

## 每一题给你的
- 历史：当前之前最多两个合并步结束时的画面（更早的在前），以及这期间已经执行的动作；开局时没有历史。\n- 当前画面。
- 目标画面：要达到的样子。
只有画面，没有坐标和速度的数值。

## 你要给的
接下来要执行的 25 个动作。动作和前面题目里的动作是同一种：每个动作是二维的 [横, 纵]，取值在 -1 到 1 之间，按时间顺序一步一步执行，每 5 个动作是一个合并步。
不要调用任何工具，直接在回答末尾给出一个 JSON：
{"动作": [[横, 纵], …共 25 个]}"""

# Ablation variant: omit executed action history between past frames (images only).
TRANSITION_PROMPT_IMAGES_ONLY = TRANSITION_PROMPT_VISUAL_WITH_ACTIONS.replace(
    "- 历史：当前之前最多两个合并步结束时的画面（更早的在前），以及这期间已经执行的动作；开局时没有历史。",
    "- 历史：当前之前最多两个合并步结束时的画面（更早的在前）；开局时没有历史。",
)

# Optional proprioceptive variant (supplies pusher coordinates and velocity alongside frames).
TRANSITION_PROMPT_PROPRIO = """接下来换一种题：不再预测，改成由你控制推杆，把物块推到目标画面里的位置和朝向。

## 每一题给你的
- 当前画面，以及当前的推杆中心坐标和推杆速度。
- 目标画面，以及目标画面那一刻的推杆中心坐标和推杆速度。
坐标和速度的定义和前面的题一样。物块只给画面，没有数值。

## 你要给的
接下来要执行的 25 个动作。动作和前面题目里的动作是同一种：每个动作是二维的 [横, 纵]，取值在 -1 到 1 之间，按时间顺序一步一步执行，每 5 个动作是一个合并步。
执行完这 25 个动作后，如果还没有到达目标，会接着给你执行后的当前画面和推杆状态，请你再写 25 个动作。
不要调用任何工具，直接在回答末尾给出一个 JSON：
{"动作": [[横, 纵], …共 25 个]}"""

# Explicit physics rules appended in the no-practice + explicit-rules baseline ablation.
EXPLICIT_PHYSICS_RULES = (
    "## 规则\n"
    + re.search(r"推杆由动作控制[^。]*。", P.SCENE_DESCRIPTION_DETAILED).group(0)
    + "\n\n"
    + P.SCENE_DESCRIPTION_DETAILED[P.SCENE_DESCRIPTION_DETAILED.index("## 动作") :]
)


def build_control_transition_turn(
    visual_only: bool = True,
    omit_action_history: bool = False,
    append_explicit_rules: bool = False,
) -> list[dict[str, Any]]:
    """Build the single-turn task-transition user message block list switching from forecasting to control."""
    if visual_only:
        text = TRANSITION_PROMPT_IMAGES_ONLY if omit_action_history else TRANSITION_PROMPT_VISUAL_WITH_ACTIONS
    else:
        text = TRANSITION_PROMPT_PROPRIO
    if append_explicit_rules:
        text += "\n\n" + EXPLICIT_PHYSICS_RULES
    return [{"type": "text", "text": text + "\n\n" + P.ACK_INSTRUCTION}]


def format_pusher_proprio(proprio: Any) -> str:
    """Format 4-D world proprioception `[pusher_x, pusher_y, vel_x, vel_y]` into normalized `[0, 1]` text."""
    p = np.asarray(proprio, dtype=np.float64) / G.WORLD_SIZE
    return f"推杆中心（{p[0]:.4f}，{p[1]:.4f}）；推杆速度（{p[2]:.4f}，{p[3]:.4f}）"


def build_proprio_control_query(
    order_index: int,
    current_frame: str | Path | np.ndarray,
    current_proprio: Any,
    goal_frame: str | Path | np.ndarray | None = None,
    goal_proprio: Any = None,
) -> list[dict[str, Any]]:
    """Build a proprioception-augmented direct-action control query."""
    if goal_frame is None:
        return [
            {
                "type": "text",
                "text": f"第 {order_index} 题，执行你上面写的 25 个动作之后，当前画面：{format_pusher_proprio(current_proprio)}",
            },
            P.encode_image_block(current_frame),
            {"type": "text", "text": "请接着给出接下来要执行的 25 个动作。"},
        ]
    return [
        {"type": "text", "text": f"第 {order_index} 题。"},
        {"type": "text", "text": f"当前画面：{format_pusher_proprio(current_proprio)}"},
        P.encode_image_block(current_frame),
        {"type": "text", "text": f"目标画面：{format_pusher_proprio(goal_proprio)}"},
        P.encode_image_block(goal_frame),
        {"type": "text", "text": "请给出接下来要执行的 25 个动作。"},
    ]


def build_direct_control_query(
    order_index: int,
    history_frames: list[str | Path | np.ndarray],
    history_actions: Any,
    current_frame: str | Path | np.ndarray,
    goal_frame: str | Path | np.ndarray,
    include_action_history: bool = True,
) -> list[dict[str, Any]]:
    """Build a visual goal-image direct-action control query (up to 2 past frames, 10 past actions, current & goal)."""
    content: list[dict[str, Any]] = [{"type": "text", "text": f"第 {order_index} 题。"}]
    n_hist = len(history_frames)
    for k, frame in enumerate(history_frames):
        content += [
            {"type": "text", "text": f"历史第 {k + 1} 张画面（当前之前 {n_hist - k} 个合并步）："},
            P.encode_image_block(frame),
        ]
    hist_act = np.asarray(history_actions)
    if include_action_history and n_hist > 0 and len(hist_act) > 0:
        content.append({"type": "text", "text": "这期间已经执行的动作：" + json.dumps(np.round(hist_act, 4).tolist())})
    content += [
        {"type": "text", "text": "当前画面："},
        P.encode_image_block(current_frame),
        {"type": "text", "text": "目标画面："},
        P.encode_image_block(goal_frame),
        {"type": "text", "text": "请给出接下来要执行的 25 个动作。"},
    ]
    return content


def parse_action_response(text: str) -> np.ndarray:
    """Extract the last `{"动作": [[dx, dy], ...]}` JSON block and return a clipped `(25, 2)` action array in `[-1, 1]`."""
    matches = [m.start() for m in re.finditer(r'\{\s*"动作"', text)]
    if not matches:
        raise ValueError('No {"动作": ...} JSON block found in model response.')
    payload, _ = json.JSONDecoder().raw_decode(text[matches[-1] :])
    actions = np.asarray(payload["动作"], dtype=np.float64)
    if actions.shape != (NUM_ACTIONS, 2):
        raise ValueError(f"Expected action array of shape ({NUM_ACTIONS}, 2), got {actions.shape}")
    if not np.isfinite(actions).all():
        raise ValueError("Action array contains non-finite values.")
    return np.clip(actions, -1.0, 1.0)
