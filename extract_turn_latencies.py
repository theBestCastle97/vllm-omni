"""Extract exact per-turn latencies (end-of-question -> first non-silent audio, text -> audio lag) from events.jsonl."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def analyze_trial(trial_dir: Path, rms_thresh: float = 0.005) -> dict:
    summary = json.loads((trial_dir / "summary.json").read_text(encoding="utf-8"))
    events = [json.loads(line) for line in (trial_dir / "events.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    # Find session start from first response event or summary stream_start_wall
    stream_start_wall = summary["stream_start_wall"]
    # Estimate mono offset from events
    mono_offset = events[0]["mono_ts"] - events[0]["wall_ts"] if events else 0.0
    stream_start_mono = stream_start_wall + mono_offset

    # Split into turns using response.done boundaries
    turns: list[dict] = []
    cur_text: list[dict] = []
    cur_audio: list[dict] = []
    cur_speak: list[dict] = []

    for ev in events:
        t = ev["type"]
        if t == "response.output_audio_transcript.delta":
            cur_text.append(ev)
        elif t == "response.output_audio.delta":
            cur_audio.append(ev)
        elif t == "response.speak":
            cur_speak.append(ev)
        elif t == "response.done":
            turns.append({"text": cur_text, "audio": cur_audio, "speak": cur_speak, "done": ev})
            cur_text, cur_audio, cur_speak = [], [], []
    if cur_text or cur_audio:
        turns.append({"text": cur_text, "audio": cur_audio, "speak": cur_speak, "done": None})

    # Note: audio chunks stream continuously across response.done (because audio may lag response.done when unpatched!).
    # So also list all contiguous non-silent audio bursts across the entire session (gap >= 8 chunks = 640 ms).
    all_audio = [e for e in events if e["type"] == "response.output_audio.delta"]
    bursts = []
    start = None
    gap = 0
    for idx, ch in enumerate(all_audio):
        if ch["rms"] >= rms_thresh:
            if start is None:
                start = idx
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= 8:
                end = idx - gap + 1
                bursts.append(
                    {
                        "start_chunk": all_audio[start]["chunk_idx"],
                        "end_chunk": all_audio[end - 1]["chunk_idx"],
                        "start_from_session_s": round(all_audio[start]["mono_ts"] - stream_start_mono, 4),
                        "end_from_session_s": round(all_audio[end - 1]["mono_ts"] - stream_start_mono, 4),
                        "first_rms": round(all_audio[start]["rms"], 5),
                        "max_rms": round(max(c["rms"] for c in all_audio[start:end]), 5),
                        "n_chunks": end - start,
                    }
                )
                start = None
                gap = 0
    if start is not None:
        end = len(all_audio) - gap
        bursts.append(
            {
                "start_chunk": all_audio[start]["chunk_idx"],
                "end_chunk": all_audio[end - 1]["chunk_idx"],
                "start_from_session_s": round(all_audio[start]["mono_ts"] - stream_start_mono, 4),
                "end_from_session_s": round(all_audio[end - 1]["mono_ts"] - stream_start_mono, 4),
                "first_rms": round(all_audio[start]["rms"], 5),
                "max_rms": round(max(c["rms"] for c in all_audio[start:end]), 5),
                "n_chunks": end - start,
            }
        )

    text_turns = []
    for i, tr in enumerate(turns):
        non_empty = [e for e in tr["text"] if e["delta"].strip()]
        text_turns.append(
            {
                "turn_idx": i,
                "transcript": "".join(e["delta"] for e in tr["text"]),
                "first_text_from_session_s": round(non_empty[0]["mono_ts"] - stream_start_mono, 4) if non_empty else None,
                "last_text_from_session_s": round(non_empty[-1]["mono_ts"] - stream_start_mono, 4) if non_empty else None,
                "done_from_session_s": round(tr["done"]["mono_ts"] - stream_start_mono, 4) if tr["done"] else None,
            }
        )

    return {
        "trial": trial_dir.name,
        "question_start_s": round(summary["question_start_frame"] * 0.08, 3),
        "question_end_s": round(summary["question_end_frame"] * 0.08, 3),
        "first_audio_chunk_from_session_s": summary["first_audio_chunk_from_session_start_s"],
        "text_turns": text_turns,
        "nonsilent_audio_bursts": bursts,
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    out = {}
    for name in ("single_q_trial1", "single_q_trial2", "turn_taking_190"):
        d = root / name
        if (d / "summary.json").exists():
            out[name] = analyze_trial(d)
    print(json.dumps(out, indent=2, ensure_ascii=False))
