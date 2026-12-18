#!/usr/bin/env python3
"""Summarize PREP formal 350-episode PushObj results (with vs. without practice record) and Wilson 95% intervals."""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def wilson_95(k: int, n: int) -> tuple[float, float]:
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return 100.0 * (center - half), 100.0 * (center + half)


def main() -> None:
    data = json.loads((HERE / "formal_pushobj_350.json").read_text(encoding="utf-8"))
    for cname, c in data["conditions"].items():
        print(f"=== {cname} ===")
        tot_ok = tot_n = 0
        for s, info in c["per_shape"].items():
            es = info["episode_successes"]
            assert len(es) == 50, (s, len(es))
            ok = sum(es)
            lo, hi = wilson_95(ok, len(es))
            print(f"  Shape {s:10s} [{info['split']:16s}]: {ok:2d}/50 ({100.0 * ok / 50.0:5.1f}%), 95% CI [{lo:4.1f}%, {hi:4.1f}%]")
            tot_ok += ok
            tot_n += len(es)
        lo, hi = wilson_95(tot_ok, tot_n)
        s4 = c["four_training_shapes_summary"]
        u3 = c["three_excluded_shapes_summary"]
        print(f"  -> Overall: {tot_ok}/{tot_n} ({100.0 * tot_ok / tot_n:.1f}%), Wilson 95% CI [{lo:.1f}%, {hi:.1f}%]")
        print(
            f"  -> 4 Practice Shapes: {s4['successes']}/{s4['episodes']} ({s4['success_rate_pct']:.1f}%) | "
            f"3 Excluded Shapes: {u3['successes']}/{u3['episodes']} ({u3['success_rate_pct']:.1f}%)\n"
        )


if __name__ == "__main__":
    main()
