#!/usr/bin/env python3
"""Aggregate Week-5 safety metrics JSONL into a per-method table.

null / None = not applicable or missing (printed as "n/a").
0.0 = measured true zero.

Usage:
  python scripts/summarize_safety_metrics.py [metrics_dir]
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, List, Optional


def load_jsonl(path: Path):
    if not path.exists():
        return []
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _mean(vals: List[Any]) -> Optional[float]:
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)


def _min(vals: List[Any]) -> Optional[float]:
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return min(vals)


def _fmt(v: Optional[float], width: int = 8, prec: int = 3) -> str:
    if v is None:
        return f"{'n/a':>{width}}"
    return f"{v:{width}.{prec}f}"


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        "diffusion-planner-cbf/metrics_logs"
    )
    summaries = load_jsonl(root / "scenario_summaries.jsonl")
    calls = load_jsonl(root / "planner_calls.jsonl")
    if not summaries and not calls:
        print(f"No metrics found in {root}")
        return 1

    print(f"Metrics dir: {root}")
    print(
        "Note: n/a = not applicable (no filter) or missing; 0.0 = measured zero.\n"
    )

    by = defaultdict(list)
    src = summaries if summaries else calls
    for r in src:
        by[r["method"]].append(r)

    hdr = (
        f"{'method':20} {'n':>5} {'interv':>8} {'|da|':>8} {'ade_m':>8} "
        f"{'min_sep':>8} {'t_tot':>8} {'t_filt':>8} {'crit':>6} {'slack':>7} {'fail':>6}"
    )
    print(hdr)
    print("-" * len(hdr))

    for method, rows in sorted(by.items()):
        n = len(rows)
        if summaries:
            interv = _mean([r.get("intervention_frequency") for r in rows])
            corr = _mean([r.get("correction_magnitude_mean_mps2") for r in rows])
            ade = _mean([r.get("traj_deviation_ade_m_mean") for r in rows])
            sep = _min([r.get("min_separation_m") for r in rows])
            t_tot = _mean([r.get("runtime_total_s_mean") for r in rows])
            t_f = _mean([r.get("runtime_filter_s_mean") for r in rows])
            crit = _mean([r.get("n_critical_agents_mean") for r in rows])
            slack = _mean([r.get("slack_steps_sum") for r in rows])
            fail = _mean([r.get("solver_failures_sum") for r in rows])
        else:
            interv = _mean([r.get("intervention_frequency") for r in rows])
            corr = _mean([r.get("correction_magnitude_mean_mps2") for r in rows])
            ade = _mean([r.get("traj_deviation_ade_m") for r in rows])
            sep = _min([r.get("min_separation_m") for r in rows])
            t_tot = _mean([r.get("runtime_total_s") for r in rows])
            t_f = _mean([r.get("runtime_filter_s") for r in rows])
            crit = _mean([r.get("n_critical_agents") for r in rows])
            slack = _mean([r.get("slack_steps") for r in rows])
            fail = _mean([r.get("solver_failures") for r in rows])

        print(
            f"{method:20} {n:5d} {_fmt(interv)} {_fmt(corr)} {_fmt(ade)} "
            f"{_fmt(sep)} {_fmt(t_tot)} {_fmt(t_f)} {_fmt(crit, 6, 2)} "
            f"{_fmt(slack, 7, 1)} {_fmt(fail, 6, 1)}"
        )

    print("\nColumns: interv=intervention freq, |da|=mean |a*-a_nom| (m/s^2),")
    print("ade_m=traj deviation, min_sep=signed capsule gap (m),")
    print("t_tot/t_filt=latency (s), crit=# critical agents, slack/fail=per-scenario sums.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
