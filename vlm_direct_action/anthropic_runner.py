"""Anthropic Messages API runner for PREP practice and direct goal-image control."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import direct_action_control as D
from . import prompts as P


def hydrate_blocks(blocks: list[dict[str, Any]], repo_root: Path) -> list[dict[str, Any]]:
    """Convert relative `image_path` blocks in saved transcripts into Anthropic base64 image blocks."""
    out: list[dict[str, Any]] = []
    for b in blocks:
        if b["type"] == "text":
            out.append({"type": "text", "text": b["text"]})
        elif b["type"] == "image_path":
            out.append(P.encode_image_block(repo_root / b["path"]))
        elif b["type"] == "image":
            out.append(copy.deepcopy(b))
        else:
            raise ValueError(f"Unsupported block type: {b['type']}")
    return out


def mark_ephemeral_cache(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach Anthropic `cache_control` breakpoint to the end of a frozen prefix message list."""
    msgs = copy.deepcopy(messages)
    for msg in reversed(msgs):
        if msg["role"] == "user":
            content = msg["content"]
            if isinstance(content, str):
                msg["content"] = [{"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}]
            elif isinstance(content, list) and content:
                content[-1] = {**content[-1], "cache_control": {"type": "ephemeral"}}
            break
    return msgs


def build_frozen_prep_messages(
    repo_root: Path,
    include_history_actions: bool = True,
) -> list[dict[str, Any]]:
    """Build the 20-message frozen PREP prefix from `practice_records/prep_4interactions_transcript.json`."""
    transcript_path = repo_root / "practice_records" / "prep_4interactions_transcript.json"
    tr = json.loads(transcript_path.read_text(encoding="utf-8"))

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"type": "text", "text": tr["task_instruction_turn"]["user_text"]}]},
        {"role": "assistant", "content": [{"type": "text", "text": tr["task_instruction_turn"]["assistant_text"]}]},
    ]
    for exch in tr["interactions"]:
        messages.append({"role": "user", "content": hydrate_blocks(exch["forecast_query_blocks"], repo_root)})
        messages.append({"role": "assistant", "content": [{"type": "text", "text": exch["assistant_forecast_text"]}]})
        messages.append({"role": "user", "content": hydrate_blocks(exch["outcome_feedback_blocks"], repo_root)})
        messages.append({"role": "assistant", "content": [{"type": "text", "text": exch["assistant_feedback_ack"]}]})

    t_key = "with_action_history" if include_history_actions else "images_only"
    trans = tr["control_transition_turns"][t_key]
    messages.append({"role": "user", "content": [{"type": "text", "text": trans["user_text"]}]})
    messages.append({"role": "assistant", "content": [{"type": "text", "text": trans["assistant_text"]}]})
    return mark_ephemeral_cache(messages)


def build_no_practice_messages(
    repo_root: Path,
    include_history_actions: bool = True,
    with_explicit_rules: bool = False,
) -> list[dict[str, Any]]:
    """Build the zero-practice baseline prefix (task instructions + direct-action transition, 0 practice problems)."""
    transcript_path = repo_root / "practice_records" / "prep_4interactions_transcript.json"
    tr = json.loads(transcript_path.read_text(encoding="utf-8"))

    if with_explicit_rules:
        t_key = "images_only_with_explicit_rules"
    else:
        t_key = "with_action_history" if include_history_actions else "images_only"
    trans = tr["control_transition_turns"][t_key]

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"type": "text", "text": tr["task_instruction_turn"]["user_text"]}]},
        {"role": "assistant", "content": [{"type": "text", "text": tr["task_instruction_turn"]["assistant_text"]}]},
        {"role": "user", "content": [{"type": "text", "text": trans["user_text"]}]},
        {"role": "assistant", "content": [{"type": "text", "text": trans["assistant_text"]}]},
    ]
    return mark_ephemeral_cache(messages)


def build_text_calibration_messages(
    repo_root: Path,
    include_history_actions: bool = True,
) -> list[dict[str, Any]]:
    """Build the 5-item physical text-calibration ablation prefix."""
    transcript_path = repo_root / "practice_records" / "prep_4interactions_transcript.json"
    tr = json.loads(transcript_path.read_text(encoding="utf-8"))
    calib_text = (repo_root / "vlm_direct_action" / "text_calibration_5items.md").read_text(encoding="utf-8").strip()

    t_key = "with_action_history" if include_history_actions else "images_only"
    trans_text = calib_text + "\n\n" + tr["control_transition_turns"][t_key]["user_text"]
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"type": "text", "text": tr["task_instruction_turn"]["user_text"]}]},
        {"role": "assistant", "content": [{"type": "text", "text": tr["task_instruction_turn"]["assistant_text"]}]},
        {"role": "user", "content": [{"type": "text", "text": trans_text}]},
        {"role": "assistant", "content": [{"type": "text", "text": "收到"}]},
    ]
    return mark_ephemeral_cache(messages)


def _serialize_assistant_content(content_blocks: list[Any]) -> tuple[list[dict[str, Any]], str]:
    """Serialize Anthropic SDK response content blocks (preserving thinking + signature blocks) and extract text."""
    serialized: list[dict[str, Any]] = []
    texts: list[str] = []
    for blk in content_blocks:
        btype = getattr(blk, "type", None) or (blk.get("type") if isinstance(blk, dict) else None)
        if btype == "thinking":
            thinking_val = getattr(blk, "thinking", "") if not isinstance(blk, dict) else blk.get("thinking", "")
            sig_val = getattr(blk, "signature", "") if not isinstance(blk, dict) else blk.get("signature", "")
            serialized.append({"type": "thinking", "thinking": thinking_val, "signature": sig_val})
        elif btype == "redacted_thinking":
            data_val = getattr(blk, "data", "") if not isinstance(blk, dict) else blk.get("data", "")
            serialized.append({"type": "redacted_thinking", "data": data_val})
        elif btype == "text":
            txt = getattr(blk, "text", "") if not isinstance(blk, dict) else blk.get("text", "")
            serialized.append({"type": "text", "text": txt})
            texts.append(txt)
    return serialized, "\n".join(texts)


def _call_messages_api(
    client: Any,
    model: str,
    messages: list[dict[str, Any]],
    thinking_budget: int,
    max_tokens: int,
) -> tuple[list[dict[str, Any]], str, dict[str, int]]:
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if thinking_budget > 0:
        kwargs["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
        if kwargs["max_tokens"] <= thinking_budget:
            kwargs["max_tokens"] = thinking_budget + 4096

    with client.messages.stream(**kwargs) as stream:
        resp = stream.get_final_message()

    content_dicts, text = _serialize_assistant_content(resp.content)
    u = resp.usage
    usage = {
        "input_tokens": int(getattr(u, "input_tokens", 0) or 0),
        "cache_creation_input_tokens": int(getattr(u, "cache_creation_input_tokens", 0) or 0),
        "cache_read_input_tokens": int(getattr(u, "cache_read_input_tokens", 0) or 0),
        "output_tokens": int(getattr(u, "output_tokens", 0) or 0),
    }
    return content_dicts, text, usage


def run_live_practice_prefix(
    client: Any,
    repo_root: Path,
    model: str,
    practice_thinking_budget: int = 32000,
    control_thinking_budget: int = 16000,
    include_history_actions: bool = True,
    checkpoint_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Execute the 4 forecasting practice interactions live on an Anthropic API key (preserving full thinking blocks)."""
    if checkpoint_path and checkpoint_path.exists():
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        print(f"[live-practice] Loaded existing frozen checkpoint from {checkpoint_path}")
        return mark_ephemeral_cache(saved["messages"])

    tr = json.loads((repo_root / "practice_records" / "prep_4interactions_transcript.json").read_text(encoding="utf-8"))
    output_mode = tr["output_representation"]
    use_vel = bool(tr["include_pusher_velocity_in_practice"])

    messages: list[dict[str, Any]] = []
    messages.append({"role": "user", "content": [{"type": "text", "text": tr["task_instruction_turn"]["user_text"]}]})
    c0, t0, u0 = _call_messages_api(
        client, model, messages, practice_thinking_budget, max_tokens=practice_thinking_budget + 1024
    )
    messages.append({"role": "assistant", "content": c0})
    print(f"[live-practice] Setup turn replied: {t0.strip()!r}, usage={u0}")

    for order, prob_id in enumerate(tr["practice_problem_order"], 1):
        pdir = repo_root / "practice_records" / "problems" / prob_id
        prob = json.loads((pdir / "problem.json").read_text(encoding="utf-8"))
        q_frames = P.problem_observation_frames(pdir, prob)
        q_blocks = P.build_forecast_query(order, prob, q_frames, output_mode, include_pusher_velocity=use_vel)

        messages = mark_ephemeral_cache(messages)
        messages.append({"role": "user", "content": q_blocks})
        t_start = time.time()
        ca, ta, ua = _call_messages_api(
            client, model, messages, practice_thinking_budget, max_tokens=practice_thinking_budget + 4096
        )
        messages.append({"role": "assistant", "content": ca})

        try:
            pred = P.parse_forecast_response(ta, output_mode)
            err = P.compute_forecast_errors(prob, pred, output_mode)
            kp_last = float(np.mean(err["keypoints_px"][-1]))
            err_msg = f"step-5 mean keypoint error = {kp_last:.1f} px"
        except Exception as exc:
            pred = None
            err_msg = f"parse warning: {exc}"

        fb_blocks = P.build_outcome_feedback(order, prob, pdir, pred, output_mode)
        messages = mark_ephemeral_cache(messages)
        messages.append({"role": "user", "content": fb_blocks})
        cf, tf, uf = _call_messages_api(
            client, model, messages, practice_thinking_budget, max_tokens=practice_thinking_budget + 1024
        )
        messages.append({"role": "assistant", "content": cf})
        print(
            f"[live-practice] Interaction {order}/4 ({prob_id}) finished in {time.time() - t_start:.1f}s: "
            f"{err_msg}, forecast_out_tokens={ua['output_tokens']}"
        )

    t_key = "with_action_history" if include_history_actions else "images_only"
    trans_user = tr["control_transition_turns"][t_key]["user_text"]
    messages = mark_ephemeral_cache(messages)
    messages.append({"role": "user", "content": [{"type": "text", "text": trans_user}]})
    ct, tt, ut = _call_messages_api(
        client, model, messages, control_thinking_budget, max_tokens=control_thinking_budget + 1024
    )
    messages.append({"role": "assistant", "content": ct})
    frozen = mark_ephemeral_cache(messages)

    if checkpoint_path:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_text(json.dumps({"model": model, "messages": frozen}, ensure_ascii=False), encoding="utf-8")
        print(f"[live-practice] Saved frozen practice checkpoint to {checkpoint_path}")
    return frozen


class AnthropicDirectActionPlanner:
    """Per-round planner continuing from the frozen PREP prefix via the Anthropic Messages API."""

    def __init__(
        self,
        client: Any,
        model: str,
        frozen_prefix_messages: list[dict[str, Any]],
        problem_order_number: int = 5,
        thinking_budget: int = 16000,
        include_history_actions: bool = True,
        max_retries: int = 2,
    ) -> None:
        self.client = client
        self.model = model
        self.prefix = mark_ephemeral_cache(frozen_prefix_messages)
        self.order = problem_order_number
        self.thinking_budget = thinking_budget
        self.include_history_actions = include_history_actions
        self.max_retries = max_retries

    def plan_25_actions(
        self,
        history_frames: list[np.ndarray],
        history_actions: np.ndarray,
        current_frame: np.ndarray,
        goal_frame: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        query_blocks = D.build_direct_control_query(
            self.order,
            history_frames,
            history_actions,
            current_frame,
            goal_frame,
            include_action_history=self.include_history_actions,
        )
        req_messages = [*self.prefix, {"role": "user", "content": query_blocks}]

        record: dict[str, Any] = {}
        for attempt in range(self.max_retries):
            t0 = time.time()
            try:
                _, text, usage = _call_messages_api(
                    self.client,
                    self.model,
                    req_messages,
                    self.thinking_budget,
                    max_tokens=max(4096, self.thinking_budget + 4096),
                )
                actions = D.parse_action_response(text)
                record = {
                    "attempt": attempt,
                    "elapsed_sec": round(time.time() - t0, 2),
                    "token_usage": usage,
                    "response_text": text,
                    "actions": actions.tolist(),
                }
                return actions, record
            except Exception as exc:
                record[f"attempt_{attempt}_error"] = f"{type(exc).__name__}: {exc}"
                if attempt + 1 < self.max_retries:
                    time.sleep(5)

        return np.zeros((D.NUM_ACTIONS, 2), dtype=np.float64), {**record, "fallback_zero_actions": True}
