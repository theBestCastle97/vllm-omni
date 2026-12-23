"""Realtime duplex latency benchmark client for Nemotron VoiceChat (PR #12835).

Streams 80 ms pcm_f32le frames in real time over /v1/realtime using the repo's
DuplexClient, records exact client-side event timestamps & per-chunk RMS, and
reports end-of-question -> first non-silent response.output_audio.delta latency.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from vllm_omni.clients.duplex import DuplexClient, write_pcm16_wav
from vllm_omni.clients.nemotron_voicechat import create_duplex_session_config

INPUT_SAMPLE_RATE_HZ = 16_000
OUTPUT_SAMPLE_RATE_HZ = 22_050
FRAME_SAMPLES = 1_280
FRAME_PERIOD_S = FRAME_SAMPLES / INPUT_SAMPLE_RATE_HZ
DEFAULT_INSTRUCTIONS = "You are NVIDIA Voice Chat. Answer briefly."


def read_wav_16k(path: Path, input_channel: int = 0) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    dtypes = {1: np.uint8, 2: np.dtype("<i2"), 4: np.dtype("<i4")}
    pcm = np.frombuffer(raw, dtype=dtypes[width]).astype(np.float32)
    pcm = (pcm - 128.0) / 128.0 if width == 1 else pcm / float(1 << (width * 8 - 1))
    if channels > 1:
        pcm = pcm.reshape(-1, channels)[:, input_channel]
    if sr != INPUT_SAMPLE_RATE_HZ:
        g = math.gcd(sr, INPUT_SAMPLE_RATE_HZ)
        pcm = resample_poly(pcm, up=INPUT_SAMPLE_RATE_HZ // g, down=sr // g)
    return np.ascontiguousarray(pcm, dtype="<f4")


def detect_speech_spans(pcm: np.ndarray, rms_thresh: float = 0.015, min_gap_frames: int = 8) -> list[tuple[int, int]]:
    """Return list of (start_frame, end_frame_exclusive) speech spans."""
    n_frames = math.ceil(pcm.size / FRAME_SAMPLES)
    active = []
    for i in range(n_frames):
        seg = pcm[i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES]
        rms = float(np.sqrt(np.mean(seg * seg))) if seg.size else 0.0
        active.append(rms >= rms_thresh)
    spans: list[tuple[int, int]] = []
    start = None
    gap = 0
    for i, is_speech in enumerate(active):
        if is_speech:
            if start is None:
                start = i
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= min_gap_frames:
                spans.append((start, i - gap + 1))
                start = None
                gap = 0
    if start is not None:
        spans.append((start, n_frames - gap))
    return spans


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    pcm = read_wav_16k(Path(args.input_wav), input_channel=args.input_channel)
    if args.single_question:
        spans = detect_speech_spans(pcm)
        if not spans or args.span_index >= len(spans):
            raise RuntimeError(f"Span {args.span_index} not found in {args.input_wav} (found {spans})")
        q_start, q_end = spans[args.span_index]
        q_pcm = pcm[q_start * FRAME_SAMPLES : q_end * FRAME_SAMPLES]
        lead_frames = round(args.lead_silence_s / FRAME_PERIOD_S)
        trail_frames = round(args.trail_silence_s / FRAME_PERIOD_S)
        pcm = np.concatenate(
            [
                np.zeros(lead_frames * FRAME_SAMPLES, dtype="<f4"),
                q_pcm,
                np.zeros(trail_frames * FRAME_SAMPLES, dtype="<f4"),
            ]
        )
        question_start_frame = lead_frames
        question_end_frame = lead_frames + (q_end - q_start)
    else:
        spans = detect_speech_spans(pcm)
        question_start_frame = spans[0][0] if spans else 0
        question_end_frame = spans[0][1] if spans else 0

    total_frames = math.ceil(pcm.size / FRAME_SAMPLES)
    if args.max_frames is not None:
        total_frames = min(total_frames, args.max_frames)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    events_log: list[dict[str, Any]] = []
    audio_chunks: list[bytes] = []
    audio_chunk_meta: list[dict[str, Any]] = []
    text_deltas: list[dict[str, Any]] = []
    speak_events: list[dict[str, Any]] = []
    done_events: list[dict[str, Any]] = []
    frame_sent_mono: dict[int, float] = {}
    frame_sent_wall: dict[int, float] = {}

    client = DuplexClient(
        args.url,
        model=args.model,
        config=create_duplex_session_config(
            instructions=args.instructions,
            idle_timeout_s=args.timeout_s,
        ),
        handshake_timeout_s=args.timeout_s,
        reconnect=None,
        heartbeat_interval_s=None,
    )

    t_stream_start_mono = 0.0
    t_stream_start_wall = 0.0

    async def consume_events() -> None:
        async for ev in client.events():
            now_m = time.monotonic()
            now_w = time.time()
            raw = dict(ev.raw)
            etype = str(raw.get("type", ""))
            rec: dict[str, Any] = {"type": etype, "mono_ts": now_m, "wall_ts": now_w}
            if etype == "response.output_audio.delta":
                b64 = str(raw.get("delta", ""))
                pcm_bytes = base64.b64decode(b64)
                audio_chunks.append(pcm_bytes)
                arr = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
                rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
                rec["chunk_idx"] = len(audio_chunk_meta)
                rec["bytes"] = len(pcm_bytes)
                rec["rms"] = rms
                audio_chunk_meta.append(rec)
            elif etype == "response.output_audio_transcript.delta":
                delta_text = str(raw.get("delta", ""))
                rec["delta"] = delta_text
                text_deltas.append(rec)
            elif etype == "response.speak":
                speak_events.append(rec)
            elif etype == "response.done":
                done_events.append(rec)
            elif etype == "error":
                rec["error"] = raw.get("error")
            events_log.append(rec)

    consume_task = asyncio.create_task(consume_events())
    await asyncio.sleep(0)
    try:
        async with client:
            session_id = client.session_id
            t_stream_start_mono = time.monotonic()
            t_stream_start_wall = time.time()
            for seq in range(total_frames):
                target_t = t_stream_start_mono + seq * FRAME_PERIOD_S
                now_m = time.monotonic()
                if target_t > now_m:
                    await asyncio.sleep(target_t - now_m)
                frame = pcm[seq * FRAME_SAMPLES : (seq + 1) * FRAME_SAMPLES]
                if frame.size < FRAME_SAMPLES:
                    frame = np.pad(frame, (0, FRAME_SAMPLES - frame.size)).astype("<f4")
                frame_sent_mono[seq] = time.monotonic()
                frame_sent_wall[seq] = time.time()
                await client.append_audio(frame.tobytes())
            await client.commit()
            await asyncio.sleep(args.drain_s)
    finally:
        consume_task.cancel()
        try:
            await consume_task
        except asyncio.CancelledError:
            pass

    q_end_mono = frame_sent_mono.get(max(question_end_frame - 1, 0), t_stream_start_mono)
    q_start_mono = frame_sent_mono.get(question_start_frame, t_stream_start_mono)

    first_audio_any = audio_chunk_meta[0] if audio_chunk_meta else None
    non_silent_after_q_start = [
        c for c in audio_chunk_meta if c["rms"] >= args.nonsilent_rms and c["mono_ts"] >= q_start_mono
    ]
    first_nonsilent = non_silent_after_q_start[0] if non_silent_after_q_start else None

    first_text_after_q_start = [
        t for t in text_deltas if t["delta"].strip() and t["mono_ts"] >= q_start_mono
    ]
    first_text = first_text_after_q_start[0] if first_text_after_q_start else None

    transcript = "".join(t["delta"] for t in text_deltas)
    all_audio = b"".join(audio_chunks)
    if all_audio:
        write_pcm16_wav(out_dir / "output.wav", all_audio, sample_rate_hz=OUTPUT_SAMPLE_RATE_HZ)

    result: dict[str, Any] = {
        "session_id": session_id,
        "input_wav": str(args.input_wav),
        "single_question": args.single_question,
        "total_frames": total_frames,
        "question_start_frame": question_start_frame,
        "question_end_frame": question_end_frame,
        "question_duration_s": round((question_end_frame - question_start_frame) * FRAME_PERIOD_S, 3),
        "stream_start_wall": t_stream_start_wall,
        "num_audio_chunks": len(audio_chunk_meta),
        "num_nonsilent_chunks_after_q_start": len(non_silent_after_q_start),
        "num_speak_events": len(speak_events),
        "num_done_events": len(done_events),
        "transcript": transcript,
        "nonsilent_rms_threshold": args.nonsilent_rms,
        "first_audio_chunk_from_session_start_s": (
            round(first_audio_any["mono_ts"] - t_stream_start_mono, 4) if first_audio_any else None
        ),
        "first_text_from_q_end_s": (
            round(first_text["mono_ts"] - q_end_mono, 4) if first_text else None
        ),
        "first_nonsilent_audio_from_q_end_s": (
            round(first_nonsilent["mono_ts"] - q_end_mono, 4) if first_nonsilent else None
        ),
        "first_nonsilent_audio_from_session_start_s": (
            round(first_nonsilent["mono_ts"] - t_stream_start_mono, 4) if first_nonsilent else None
        ),
        "first_nonsilent_audio_chunk_idx": first_nonsilent["chunk_idx"] if first_nonsilent else None,
        "first_nonsilent_audio_rms": round(first_nonsilent["rms"], 6) if first_nonsilent else None,
        "text_to_nonsilent_audio_lag_s": (
            round(first_nonsilent["mono_ts"] - first_text["mono_ts"], 4)
            if (first_nonsilent and first_text)
            else None
        ),
        "first_10_nonsilent_chunks": [
            {
                "chunk_idx": c["chunk_idx"],
                "from_q_end_s": round(c["mono_ts"] - q_end_mono, 4),
                "from_start_s": round(c["mono_ts"] - t_stream_start_mono, 4),
                "rms": round(c["rms"], 5),
            }
            for c in non_silent_after_q_start[:10]
        ],
    }

    (out_dir / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "events.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events_log), encoding="utf-8"
    )
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--input-wav", required=True)
    p.add_argument("--input-channel", type=int, default=0)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--instructions", default=DEFAULT_INSTRUCTIONS)
    p.add_argument("--single-question", action="store_true")
    p.add_argument("--span-index", type=int, default=1)
    p.add_argument("--lead-silence-s", type=float, default=2.0)
    p.add_argument("--trail-silence-s", type=float, default=10.0)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--nonsilent-rms", type=float, default=0.005)
    p.add_argument("--drain-s", type=float, default=3.0)
    p.add_argument("--timeout-s", type=float, default=180.0)
    args = p.parse_args()
    res = asyncio.run(run_benchmark(args))
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
