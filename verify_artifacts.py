#!/usr/bin/env python3
"""Zero-dependency verifier for PR #12835 Nemotron VoiceChat H20 benchmark artifacts.

Recomputes per-chunk RMS directly from each paired `output.wav` (22,050 Hz, 16-bit PCM mono)
using the chunk byte lengths in `events.jsonl`, verifies every burst against the explicit
spoken-utterance boundaries in `utterance_annotations.json`, checks word-for-word text
transcript parity, flags missing audible turns (e.g. `pr_12835_37a78af/turn_taking_190`
Turn 1 greeting), and summarizes the Stage 1 scheduler + `_native_preprocess` span traces.
"""

from __future__ import annotations

import array
import base64
import json
import math
import sys
import wave
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR / "results"
ANNOTATIONS_PATH = BASE_DIR / "utterance_annotations.json"
RMS_THRESHOLD = 0.005
BURST_GAP_CHUNKS = 8


def _pcm16_rms(chunk_bytes: bytes) -> float:
    if not chunk_bytes:
        return 0.0
    samples = array.array("h")
    samples.frombytes(chunk_bytes)
    if sys.byteorder != "little":
        samples.byteswap()
    return math.sqrt(sum((s / 32768.0) ** 2 for s in samples) / len(samples))


def verify_trial(trial_dir: Path, rec_ann: dict) -> dict:
    summary = json.loads((trial_dir / "summary.json").read_text(encoding="utf-8"))
    events = [
        json.loads(line)
        for line in (trial_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    audio_events = [e for e in events if e["type"] == "response.output_audio.delta"]

    with wave.open(str(trial_dir / "output.wav"), "rb") as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw_pcm = wf.readframes(wf.getnframes())

    total_ev_bytes = sum(e["bytes"] for e in audio_events)
    if total_ev_bytes != len(raw_pcm):
        raise AssertionError(
            f"{trial_dir}: WAV PCM bytes ({len(raw_pcm)}) != sum of event chunk bytes ({total_ev_bytes})"
        )

    stream_start_wall = summary["stream_start_wall"]
    mono_offset = events[0]["mono_ts"] - events[0]["wall_ts"]
    stream_start_mono = stream_start_wall + mono_offset

    pos = 0
    max_rms_diff = 0.0
    recomputed_chunks = []
    for e in audio_events:
        nbytes = e["bytes"]
        rms_wav = _pcm16_rms(raw_pcm[pos : pos + nbytes])
        pos += nbytes
        max_rms_diff = max(max_rms_diff, abs(rms_wav - e["rms"]))
        recomputed_chunks.append(
            {
                "chunk_idx": e["chunk_idx"],
                "t_s": e["mono_ts"] - stream_start_mono,
                "rms_wav": rms_wav,
                "rms_event": e["rms"],
            }
        )

    # Split text turns by response.done
    text_turns = []
    cur_text = []
    for e in events:
        if e["type"] == "response.output_audio_transcript.delta":
            cur_text.append(e)
        elif e["type"] == "response.done":
            non_empty = [x for x in cur_text if x["delta"].strip()]
            text_turns.append(
                {
                    "transcript": "".join(x["delta"] for x in cur_text),
                    "first_text_s": (non_empty[0]["mono_ts"] - stream_start_mono) if non_empty else None,
                }
            )
            cur_text = []
    if cur_text:
        non_empty = [x for x in cur_text if x["delta"].strip()]
        text_turns.append(
            {
                "transcript": "".join(x["delta"] for x in cur_text),
                "first_text_s": (non_empty[0]["mono_ts"] - stream_start_mono) if non_empty else None,
            }
        )

    # Group contiguous non-silent bursts using WAV-recomputed RMS >= 0.005
    bursts = []
    start = None
    gap = 0
    for idx, ch in enumerate(recomputed_chunks):
        if ch["rms_wav"] >= RMS_THRESHOLD:
            if start is None:
                start = idx
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= BURST_GAP_CHUNKS:
                end = idx - gap + 1
                bursts.append((start, end))
                start = None
                gap = 0
    if start is not None:
        bursts.append((start, len(recomputed_chunks) - gap))

    ann_bursts = rec_ann["bursts"]
    if len(bursts) != len(ann_bursts):
        raise AssertionError(
            f"{trial_dir}: detected {len(bursts)} bursts, annotations list {len(ann_bursts)}"
        )

    burst_info = []
    for (s, e), ann in zip(bursts, ann_bursts):
        sc = recomputed_chunks[s]["chunk_idx"]
        ec = recomputed_chunks[e - 1]["chunk_idx"]
        if (sc, ec) != (ann["start_chunk"], ann["end_chunk"]):
            raise AssertionError(
                f"{trial_dir}: burst ({sc}, {ec}) != annotated ({ann['start_chunk']}, {ann['end_chunk']})"
            )
        burst_info.append(
            {
                "turn_id": ann["turn_id"],
                "role": ann["role"],
                "spoken_text": ann["spoken_text"],
                "start_chunk": sc,
                "end_chunk": ec,
                "wav_start_s": round(sc * 0.08, 2),
                "wav_end_s": round((ec + 1) * 0.08, 2),
                "start_s": recomputed_chunks[s]["t_s"],
                "end_s": recomputed_chunks[e - 1]["t_s"],
                "first_rms": recomputed_chunks[s]["rms_wav"],
                "max_rms": max(c["rms_wav"] for c in recomputed_chunks[s:e]),
                "n_chunks": e - s,
            }
        )

    # Verify any annotated missing audible turns against WAV-recomputed RMS
    for missing in rec_ann.get("missing_audible_turns", []):
        lo, hi = missing["chunks_checked"]
        window_max = max(c["rms_wav"] for c in recomputed_chunks if lo <= c["chunk_idx"] <= hi)
        if window_max >= RMS_THRESHOLD:
            raise AssertionError(
                f"{trial_dir}: annotated missing turn {missing['turn_id']} has RMS {window_max:.5f} >= {RMS_THRESHOLD}"
            )

    full_transcript = "".join(
        e["delta"] for e in events if e["type"] == "response.output_audio_transcript.delta"
    )
    return {
        "session_id": summary["session_id"],
        "wav_format": f"{nch}ch/{sr}Hz/{sw * 8}bit",
        "wav_pcm_bytes": len(raw_pcm),
        "num_chunks": len(audio_events),
        "max_rms_diff_wav_vs_event": max_rms_diff,
        "full_transcript": full_transcript,
        "text_turns": [t for t in text_turns if t["transcript"]],
        "bursts": burst_info,
        "missing_audible_turns": rec_ann.get("missing_audible_turns", []),
    }


def _turn_start_burst(trial_info: dict, turn_id: str) -> dict | None:
    matches = [b for b in trial_info["bursts"] if b["turn_id"] == turn_id and b["role"] == "turn_start"]
    if len(matches) > 1:
        raise AssertionError(f"Multiple turn_start bursts for {turn_id}")
    return matches[0] if matches else None


def summarize_stage1(obs_path: Path) -> dict:
    sched1 = []
    by_req: dict[str, list[dict]] = defaultdict(list)
    for line in obs_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("event") == "scheduler_first_step" and rec.get("stage_id") == 1:
            sched1.append(rec)
        elif rec.get("event") == "talker_preprocess":
            by_req[rec["req_id"]].append(rec)

    sessions = []
    for s in sched1:
        rid = s["req_id"]
        sid = base64.b64decode(rid.split(".")[1]).decode("utf-8")
        rows = by_req[rid]
        prefill = [r for r in rows if r["offset"] < r["init_len"]]
        live = [r for r in rows if r["offset"] >= r["init_len"]]
        lags = [r["timeline_len"] - r["step"] for r in live]
        sessions.append(
            {
                "session_id": sid,
                "req_id": rid,
                "first_sched_prompt_tokens": s["num_prompt_tokens"],
                "first_sched_tokens": s["scheduled_tokens"],
                "prefill_steps": len(prefill),
                "first_span": (prefill[0]["offset"], prefill[0]["span"]) if prefill else None,
                "first_live_elapsed_s": live[0]["elapsed_from_first_s"] if live else None,
                "first_live_timeline_len": live[0]["timeline_len"] if live else None,
                "lag_min_med_max": (min(lags), sorted(lags)[len(lags) // 2], max(lags)) if lags else None,
            }
        )
    return {"sessions": sessions}


def main() -> None:
    annotations = json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))["recordings"]
    runs = {}
    for label in ("baseline_main_74020ac", "pr_12835_37a78af"):
        run_dir = ROOT / label
        s1 = summarize_stage1(run_dir / "observer.jsonl")
        trials = {
            name: verify_trial(run_dir / name, annotations[f"{label}/{name}"])
            for name in ("single_q_trial1", "single_q_trial2", "turn_taking_190")
        }
        runs[label] = {"stage1": s1, "trials": trials}

        print(f"=== {label} ===")
        print("Stage 1 sessions (warmup + 3 client trials):")
        for sess in s1["sessions"]:
            elapsed_str = (
                f"{sess['first_live_elapsed_s']}s" if sess["first_live_elapsed_s"] is not None else "N/A (warmup)"
            )
            print(
                f"  {sess['session_id']}: first_sched={sess['first_sched_prompt_tokens']}/{sess['first_sched_tokens']}, "
                f"prefill_steps={sess['prefill_steps']}, first_span={sess['first_span']}, "
                f"first_live_elapsed={elapsed_str} (timeline_len={sess['first_live_timeline_len']}), "
                f"lag(min/med/max)={sess['lag_min_med_max']}"
            )
        for name, info in trials.items():
            print(
                f"  [{name}] sid={info['session_id']} wav={info['wav_format']} "
                f"chunks={info['num_chunks']} max_rms_diff={info['max_rms_diff_wav_vs_event']:.2e}"
            )
            print(f"    text_transcript: {info['full_transcript']!r}")
            for i, tt in enumerate(info["text_turns"]):
                print(f"    text_turn[{i}]: t={tt['first_text_s']:.3f}s {tt['transcript']!r}")
            for missing in info["missing_audible_turns"]:
                print(
                    f"    [FLAG] missing audible {missing['turn_id']}: "
                    f"chunks {missing['chunks_checked'][0]}..{missing['chunks_checked'][1]} "
                    f"max_rms={missing['max_chunk_rms']:.5f} (< {RMS_THRESHOLD})"
                )
            for b in info["bursts"]:
                print(
                    f"    audio[{b['turn_id']}/{b['role']}]: chunks {b['start_chunk']}..{b['end_chunk']} "
                    f"(wav {b['wav_start_s']:.2f}..{b['wav_end_s']:.2f}s, recv {b['start_s']:.3f}..{b['end_s']:.3f}s, "
                    f"first_rms={b['first_rms']:.5f}) -> {b['spoken_text']!r}"
                )
        print()

    base = runs["baseline_main_74020ac"]["trials"]
    head = runs["pr_12835_37a78af"]["trials"]
    for name in ("single_q_trial1", "single_q_trial2", "turn_taking_190"):
        assert base[name]["full_transcript"] == head[name]["full_transcript"], f"Transcript mismatch in {name}"
    print("Text-event transcript parity check: ALL 3 PAIRED SESSIONS WORD-FOR-WORD IDENTICAL.")
    print("Audible-turn note: pr_12835_37a78af/turn_taking_190 has no audible Turn 1 greeting (max RMS 0.00073);")
    print("  the turn_taking_190 latency comparison below is therefore scoped specifically to the Turn 2 recipe_reply.")
    print()
    print("Reproduced spoken-turn-aligned latency comparisons (WAV-recomputed RMS >= 0.005):")
    for trial, q_end_s, text_turn_idx in (
        ("single_q_trial1", 3.92, 1),
        ("single_q_trial2", 3.92, 1),
        ("turn_taking_190", 7.84, 1),
    ):
        bb = _turn_start_burst(base[trial], "recipe_reply")
        hb = _turn_start_burst(head[trial], "recipe_reply")
        assert bb is not None and hb is not None
        bt = base[trial]["text_turns"][text_turn_idx]["first_text_s"]
        ht = head[trial]["text_turns"][text_turn_idx]["first_text_s"]
        print(
            f"  {trial} [recipe_reply]: q_end->audio baseline={bb['start_s'] - q_end_s:.3f}s "
            f"(chunk {bb['start_chunk']}, rms={bb['first_rms']:.4f}) "
            f"vs PR={hb['start_s'] - q_end_s:.3f}s (chunk {hb['start_chunk']}, rms={hb['first_rms']:.4f}) "
            f"| text->audio baseline={bb['start_s'] - bt:.3f}s vs PR={hb['start_s'] - ht:.3f}s"
        )
    for trial in ("single_q_trial1", "single_q_trial2"):
        bb = _turn_start_burst(base[trial], "greeting")
        hb = _turn_start_burst(head[trial], "greeting")
        assert bb is not None and hb is not None
        bt = base[trial]["text_turns"][0]["first_text_s"]
        ht = head[trial]["text_turns"][0]["first_text_s"]
        print(
            f"  {trial} [greeting]: text->audio baseline={bb['start_s'] - bt:.3f}s "
            f"(chunk {bb['start_chunk']}) vs PR={hb['start_s'] - ht:.3f}s (chunk {hb['start_chunk']})"
        )


if __name__ == "__main__":
    main()
