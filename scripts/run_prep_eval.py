#!/usr/bin/env python3
"""Closed-loop PushObj-5a evaluation and offline trajectory replay for PREP.

Examples:
  1. Replay stored trajectories across all 350 PushObj episodes in PushT-v1:
       python scripts/run_prep_eval.py --mode replay-stored

  2. Closed-loop control with the frozen 4-interaction PREP prefix:
       export ANTHROPIC_API_KEY="sk-ant-..."
       python scripts/run_prep_eval.py --mode prep --shapes L T + --episodes 0-9

  3. Live 4-interaction practice followed by closed-loop control:
       export ANTHROPIC_API_KEY="sk-ant-..."
       python scripts/run_prep_eval.py --mode live-practice --checkpoint-file outputs/live_ckpt.json --shapes L --episodes 0-4
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import stable_worldmodel as swm

from vlm_direct_action.anthropic_runner import (
    AnthropicDirectActionPlanner,
    build_frozen_prep_messages,
    build_no_practice_messages,
    build_text_calibration_messages,
    run_live_practice_prefix,
)

ALL_SHAPES = ["I", "square", "Z", "small_tee", "L", "T", "+"]
PRACTICE_SHAPES = {"I", "square", "Z", "small_tee"}
SHAPE_IDS = {"L": 1, "T": 2, "Z": 3, "square": 4, "I": 5, "small_tee": 6, "+": 7}


def wilson_95(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return 100.0 * (center - half), 100.0 * (center + half)


def parse_episode_indices(spec: str, max_episodes: int = 50) -> list[int]:
    if spec.strip().lower() == "all":
        return list(range(max_episodes))
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(part))
    for idx in out:
        if idx < 0 or idx >= max_episodes:
            raise ValueError(f"Episode index {idx} out of range [0, {max_episodes - 1}]")
    return sorted(set(out))


def solver_roundtrip_action(raw_action: np.ndarray, a_mean: np.ndarray, a_scale: np.ndarray) -> np.ndarray:
    """Match WorldModelPolicy + sklearn StandardScaler float32 solver-space round-trip before stepping PushT-v1."""
    x = ((np.asarray(raw_action, dtype=np.float64) - a_mean) / a_scale).astype(np.float32)
    x *= a_scale
    x += a_mean
    return x


def load_episode_images(images_npz: Any, shape: str, ep_idx: int) -> tuple[np.ndarray, np.ndarray]:
    sname = "plus" if shape == "+" else shape
    init_bytes = bytes(images_npz[f"{sname}_{ep_idx:02d}_init"])
    goal_bytes = bytes(images_npz[f"{sname}_{ep_idx:02d}_goal"])
    init_rgb = np.array(Image.open(io.BytesIO(init_bytes)).convert("RGB"))
    goal_rgb = np.array(Image.open(io.BytesIO(goal_bytes)).convert("RGB"))
    return init_rgb, goal_rgb


def run_offline_replay(shapes: list[str], episode_indices: list[int], condition_filter: str) -> None:
    proto = json.loads((REPO_ROOT / "pushobj_protocol" / "formal_pushobj_5a_episodes.json").read_text(encoding="utf-8"))
    actions_data = json.loads((REPO_ROOT / "results" / "formal_pushobj_350_actions.json").read_text(encoding="utf-8"))

    a_mean = np.asarray(proto["action_standard_scaler"]["mean"], dtype=np.float64)
    a_scale = np.asarray(proto["action_standard_scaler"]["scale"], dtype=np.float64)

    conds = list(actions_data["conditions"].keys())
    if condition_filter != "both":
        conds = [condition_filter]

    for cond in conds:
        print(f"=== Offline Physics Replay: {cond} ===")
        tot_ok = tot_n = 0
        seen_ok = seen_n = 0
        unseen_ok = unseen_n = 0
        t0 = time.time()

        for s in shapes:
            specs = [proto["shapes"][s][i] for i in episode_indices]
            ep_recs = [actions_data["conditions"][cond][s][i] for i in episode_indices]
            n = len(specs)

            world = swm.World(
                "swm/PushT-v1",
                num_envs=n,
                image_shape=(224, 224),
                max_episode_steps=250,
                init_value={"block.shape": SHAPE_IDS[s]},
            )
            world.reset(seed=[sp["seed"] for sp in specs])
            for i, sp in enumerate(specs):
                env_u = world.envs.envs[i].unwrapped
                env_u._set_state(np.asarray(sp["init_state"], dtype=np.float64))
                env_u._set_goal_state(np.asarray(sp["goal_state"], dtype=np.float64))

            ep_succ = np.zeros(n, dtype=bool)
            ep_step = np.full(n, -1, dtype=int)
            for step_t in range(125):
                rnd_idx = step_t // 25
                sub_idx = step_t % 25
                batch_act = np.zeros((n, 2), dtype=np.float32)
                for i in range(n):
                    if ep_succ[i]:
                        continue
                    rds = ep_recs[i]["rounds"]
                    raw_a = (
                        np.asarray(rds[rnd_idx]["actions"][sub_idx], dtype=np.float64)
                        if rnd_idx < len(rds)
                        else np.zeros(2, dtype=np.float64)
                    )
                    batch_act[i] = solver_roundtrip_action(raw_a, a_mean, a_scale)
                mask = ~ep_succ if not (~ep_succ).all() else None
                _, _, term, _, _ = world.envs.step(batch_act, mask=mask)
                newly = np.asarray(term, dtype=bool) & (~ep_succ)
                ep_step[newly] = step_t + 1
                ep_succ |= np.asarray(term, dtype=bool)
                if ep_succ.all():
                    break
            world.envs.close()

            ok = int(ep_succ.sum())
            lo, hi = wilson_95(ok, n)
            split_tag = "seen_in_practice" if s in PRACTICE_SHAPES else "unseen_shape"
            print(f"  Shape {s:10s} [{split_tag:16s}]: {ok:2d}/{n:<2d} ({100.0 * ok / n:5.1f}%), 95% CI [{lo:4.1f}%, {hi:4.1f}%]")
            tot_ok += ok
            tot_n += n
            if s in PRACTICE_SHAPES:
                seen_ok += ok
                seen_n += n
            else:
                unseen_ok += ok
                unseen_n += n

        lo, hi = wilson_95(tot_ok, tot_n)
        print(f"  -> Overall: {tot_ok}/{tot_n} ({100.0 * tot_ok / tot_n:.1f}%), Wilson 95% CI [{lo:.1f}%, {hi:.1f}%] ({time.time() - t0:.1f}s)")
        if seen_n and unseen_n:
            print(
                f"  -> 4 Practice Shapes: {seen_ok}/{seen_n} ({100.0 * seen_ok / seen_n:.1f}%) | "
                f"3 Excluded Shapes: {unseen_ok}/{unseen_n} ({100.0 * unseen_ok / unseen_n:.1f}%)"
            )
        print()


def evaluate_single_episode_live(
    planner: AnthropicDirectActionPlanner,
    shape: str,
    spec: dict[str, Any],
    init_rgb: np.ndarray,
    goal_rgb: np.ndarray,
    a_mean: np.ndarray,
    a_scale: np.ndarray,
    call_log_dir: Path,
) -> dict[str, Any]:
    ep_idx = int(spec["episode_index"])
    world = swm.World(
        "swm/PushT-v1",
        num_envs=1,
        image_shape=(224, 224),
        max_episode_steps=250,
        init_value={"block.shape": SHAPE_IDS[shape]},
    )
    world.reset(seed=[spec["seed"]])
    env_u = world.envs.envs[0].unwrapped
    env_u._set_state(np.asarray(spec["init_state"], dtype=np.float64))
    env_u._set_goal_state(np.asarray(spec["goal_state"], dtype=np.float64))

    current_frame = init_rgb
    history_frames: list[np.ndarray] = []
    history_actions = np.zeros((0, 2), dtype=np.float64)

    succeeded = False
    success_step = -1
    step_count = 0
    rounds_log: list[dict[str, Any]] = []

    try:
        for rnd in range(1, 6):
            if succeeded:
                break
            actions_25, rec = planner.plan_25_actions(
                history_frames=history_frames,
                history_actions=history_actions,
                current_frame=current_frame,
                goal_frame=goal_rgb,
            )
            call_log_dir.mkdir(parents=True, exist_ok=True)
            (call_log_dir / f"ep{ep_idx:02d}_round{rnd}.json").write_text(
                json.dumps({"shape": shape, "episode_index": ep_idx, "round": rnd, **rec}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            rounds_log.append({"round": rnd, "token_usage": rec.get("token_usage", {}), "actions": actions_25.tolist()})

            round_frames: dict[int, np.ndarray] = {}
            for sub_i in range(25):
                env_act = solver_roundtrip_action(actions_25[sub_i], a_mean, a_scale).reshape(1, 2)
                _, _, term, _, infos = world.envs.step(env_act)
                step_count += 1
                if sub_i + 1 in (15, 20, 25):
                    round_frames[sub_i + 1] = np.asarray(infos["pixels"][0, 0], dtype=np.uint8).copy()
                if bool(term[0]) and not succeeded:
                    succeeded = True
                    success_step = step_count

            # Match WorldModelPolicy(history_len=3, action_block=5): two strided frames before current (t=15, t=20)
            # and the 10 actions executed between t=15 and t=25 (actions_25[15:25]).
            history_frames = [round_frames[15], round_frames[20]]
            history_actions = actions_25[15:25].copy()
            current_frame = round_frames[25]
    finally:
        world.envs.close()

    return {
        "episode_index": ep_idx,
        "success": succeeded,
        "success_step": success_step,
        "rounds_executed": len(rounds_log),
    }


def run_live_evaluation(args: argparse.Namespace, shapes: list[str], episode_indices: list[int]) -> None:
    try:
        import anthropic
    except ImportError as exc:
        raise SystemExit("Please install the Anthropic SDK first: pip install anthropic") from exc

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY environment variable is required for live VLM evaluation.")

    client = anthropic.Anthropic()
    include_hist_act = not args.images_only

    if args.mode == "prep":
        prefix_msgs = build_frozen_prep_messages(REPO_ROOT, include_history_actions=include_hist_act)
        order_num = 5
    elif args.mode == "live-practice":
        ckpt = Path(args.checkpoint_file) if args.checkpoint_file else (Path(args.output_dir) / "live_practice_checkpoint.json")
        prefix_msgs = run_live_practice_prefix(
            client=client,
            repo_root=REPO_ROOT,
            model=args.model,
            practice_thinking_budget=args.practice_thinking_tokens,
            control_thinking_budget=args.control_thinking_tokens,
            include_history_actions=include_hist_act,
            checkpoint_path=ckpt,
        )
        order_num = 5
    elif args.mode == "no-practice":
        prefix_msgs = build_no_practice_messages(
            REPO_ROOT, include_history_actions=include_hist_act, with_explicit_rules=args.explicit_rules
        )
        order_num = 1
    elif args.mode == "text-calibration":
        prefix_msgs = build_text_calibration_messages(REPO_ROOT, include_history_actions=include_hist_act)
        order_num = 1
    else:
        raise ValueError(f"Unexpected mode: {args.mode}")

    planner = AnthropicDirectActionPlanner(
        client=client,
        model=args.model,
        frozen_prefix_messages=prefix_msgs,
        problem_order_number=order_num,
        thinking_budget=args.control_thinking_tokens,
        include_history_actions=include_hist_act,
    )

    proto = json.loads((REPO_ROOT / "pushobj_protocol" / "formal_pushobj_5a_episodes.json").read_text(encoding="utf-8"))
    images_npz = np.load(REPO_ROOT / "pushobj_protocol" / "formal_pushobj_5a_images.npz")
    a_mean = np.asarray(proto["action_standard_scaler"]["mean"], dtype=np.float64)
    a_scale = np.asarray(proto["action_standard_scaler"]["scale"], dtype=np.float64)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "mode": args.mode,
        "model": args.model,
        "include_history_actions": include_hist_act,
        "control_thinking_tokens": args.control_thinking_tokens,
        "per_shape": {},
    }

    tot_ok = tot_n = 0
    for s in shapes:
        sname = "plus" if s == "+" else s
        specs = [proto["shapes"][s][i] for i in episode_indices]
        tasks = [
            (sp, *load_episode_images(images_npz, s, int(sp["episode_index"])))
            for sp in specs
        ]
        call_dir = out_dir / "calls" / sname
        print(f"[eval] Running shape {s} ({len(tasks)} episodes, workers={args.workers})...")
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            ep_results = list(
                pool.map(
                    lambda item: evaluate_single_episode_live(
                        planner, s, item[0], item[1], item[2], a_mean, a_scale, call_dir
                    ),
                    tasks,
                )
            )
        ep_results.sort(key=lambda r: r["episode_index"])
        ok = sum(1 for r in ep_results if r["success"])
        n = len(ep_results)
        lo, hi = wilson_95(ok, n)
        print(f"  Shape {s:10s}: {ok}/{n} ({100.0 * ok / n:.1f}%), 95% CI [{lo:.1f}%, {hi:.1f}%]")
        summary["per_shape"][s] = {
            "num_episodes": n,
            "num_successes": ok,
            "success_rate_pct": round(100.0 * ok / n, 2),
            "episodes": ep_results,
        }
        tot_ok += ok
        tot_n += n

    lo, hi = wilson_95(tot_ok, tot_n)
    summary["overall"] = {
        "num_episodes": tot_n,
        "num_successes": tot_ok,
        "success_rate_pct": round(100.0 * tot_ok / tot_n, 2) if tot_n else 0.0,
        "wilson_95_ci_pct": [round(lo, 2), round(hi, 2)],
    }
    out_file = out_dir / "metrics_summary.json"
    out_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nOverall: {tot_ok}/{tot_n} ({100.0 * tot_ok / tot_n:.1f}%), saved to {out_file}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--mode",
        choices=("replay-stored", "prep", "live-practice", "no-practice", "text-calibration"),
        default="replay-stored",
        help="Evaluation mode: offline physics replay (`replay-stored`) or live Anthropic API control.",
    )
    ap.add_argument("--shapes", nargs="+", default=ALL_SHAPES, choices=ALL_SHAPES, help="Shapes to evaluate.")
    ap.add_argument("--episodes", default="all", help="Episode indices per shape, e.g. `all`, `0-9`, or `0,1,2`.")
    ap.add_argument(
        "--replay-condition",
        choices=("both", "prep_with_practice_record", "baseline_without_practice_record"),
        default="both",
        help="Condition(s) to replay in `--mode replay-stored`.",
    )
    ap.add_argument("--model", default="claude-opus-5-5", help="Anthropic model identifier for live API modes.")
    ap.add_argument("--practice-thinking-tokens", type=int, default=32000, help="Thinking budget for `--mode live-practice`.")
    ap.add_argument("--control-thinking-tokens", type=int, default=16000, help="Thinking budget per 25-action control round.")
    ap.add_argument("--images-only", action="store_true", help="Omit executed action history between history frames.")
    ap.add_argument("--explicit-rules", action="store_true", help="Append explicit physics rules (for `--mode no-practice --images-only`).")
    ap.add_argument("--workers", type=int, default=2, help="Parallel episode workers for live API evaluation.")
    ap.add_argument("--checkpoint-file", default=None, help="Path to load/save frozen checkpoint in `--mode live-practice`.")
    ap.add_argument("--output-dir", default="outputs/prep_eval", help="Directory for live evaluation logs and metrics.")
    args = ap.parse_args()

    episode_indices = parse_episode_indices(args.episodes)
    if args.mode == "replay-stored":
        run_offline_replay(args.shapes, episode_indices, args.replay_condition)
    else:
        run_live_evaluation(args, args.shapes, episode_indices)


if __name__ == "__main__":
    main()
