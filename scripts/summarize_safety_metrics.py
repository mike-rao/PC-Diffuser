#!/usr/bin/env python3
"""Aggregate Week-5 safety metrics JSONL into a per-method table.

Usage:
  python scripts/summarize_safety_metrics.py [metrics_dir]
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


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


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        "diffusion-planner-cbf/metrics_logs"
    )
    summaries = load_jsonl(root / "scenario_summaries.jsonl")
    if not summaries:
        calls = load_jsonl(root / "planner_calls.jsonl")
        if not calls:
            print(f"No metrics found in {root}")
            return 1
        # Fall back: aggregate calls directly
        by = defaultdict(list)
        for r in calls:
            by[r["method"]].append(r)
        print(f"{'method':20} {'n_calls':>7} {'interv':>8} {'ade_m':>8} {'min_sep':>8} {'t_tot':>8} {'t_filt':>8}")
        for method, rows in sorted(by.items()):
            n = len(rows)
            interv = sum(r["intervention_frequency"] for r in rows) / n
            ade = sum(r["traj_deviation_ade_m"] for r in rows) / n
            seps = [r["min_separation_m"] for r in rows if r["min_separation_m"] is not None]
            min_sep = min(seps) if seps else float("nan")
            t_tot = sum(r["runtime_total_s"] for r in rows) / n
            t_f = sum(r["runtime_filter_s"] for r in rows) / n
            print(f"{method:20} {n:7d} {interv:8.3f} {ade:8.3f} {min_sep:8.3f} {t_tot:8.3f} {t_f:8.3f}")
        return 0

    by = defaultdict(list)
    for r in summaries:
        by[r["method"]].append(r)

    print(f"Metrics dir: {root}")
    print(
        f"{'method':20} {'n_scen':>6} {'interv':>8} {'1st_int':>8} "
        f"{'ade_m':>8} {'min_sep':>8} {'t_tot':>8} {'t_diff':>8} {'t_filt':>8}"
    )
    for method, rows in sorted(by.items()):
        n = len(rows)
        interv = sum(r["intervention_frequency"] for r in rows) / n
        first = sum(r["first_step_intervention_rate"] for r in rows) / n
        ade = sum(r["traj_deviation_ade_m_mean"] for r in rows) / n
        seps = [r["min_separation_m"] for r in rows if r["min_separation_m"] is not None]
        min_sep = min(seps) if seps else float("nan")
        t_tot = sum(r["runtime_total_s_mean"] for r in rows) / n
        t_d = sum(r["runtime_diffusion_s_mean"] for r in rows) / n
        t_f = sum(r["runtime_filter_s_mean"] for r in rows) / n
        print(
            f"{method:20} {n:6d} {interv:8.3f} {first:8.3f} "
            f"{ade:8.3f} {min_sep:8.3f} {t_tot:8.3f} {t_d:8.3f} {t_f:8.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
