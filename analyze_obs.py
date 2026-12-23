"""Analyze Stage 1 observer logs and client benchmark summaries."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def summarize_obs(path: Path) -> dict:
    sched_first = []
    by_req: dict[str, list[dict]] = defaultdict(list)
    if not path.exists():
        return {"error": f"missing {path}"}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("event") == "scheduler_first_step":
            sched_first.append(rec)
        elif rec.get("event") == "talker_preprocess":
            by_req[rec["req_id"]].append(rec)

    req_summaries = {}
    for req_id, rows in by_req.items():
        prefill_rows = [r for r in rows if r["offset"] < r["init_len"]]
        live_rows = [r for r in rows if r["offset"] >= r["init_len"]]
        first_live = live_rows[0] if live_rows else None
        lags = [r["timeline_len"] - r["step"] for r in live_rows]
        req_summaries[req_id] = {
            "total_calls": len(rows),
            "init_len": rows[0]["init_len"] if rows else None,
            "prefill_step_count": len(prefill_rows),
            "prefill_steps_first_5": [
                {"call_idx": r["call_idx"], "offset": r["offset"], "span": r["span"], "elapsed_s": r["elapsed_from_first_s"]}
                for r in prefill_rows[:5]
            ],
            "first_live_step": (
                {
                    "call_idx": first_live["call_idx"],
                    "offset": first_live["offset"],
                    "span": first_live["span"],
                    "step": first_live["step"],
                    "timeline_len": first_live["timeline_len"],
                    "elapsed_from_first_s": first_live["elapsed_from_first_s"],
                }
                if first_live
                else None
            ),
            "live_lag_min": min(lags) if lags else None,
            "live_lag_median": sorted(lags)[len(lags) // 2] if lags else None,
            "live_lag_max": max(lags) if lags else None,
        }
    stage1_sched = [r for r in sched_first if r.get("stage_id") == 1]
    return {
        "stage1_first_schedules": stage1_sched,
        "all_first_schedules": sched_first,
        "talker_requests": req_summaries,
    }


if __name__ == "__main__":
    obs_path = Path(sys.argv[1])
    print(json.dumps(summarize_obs(obs_path), indent=2, ensure_ascii=False))
