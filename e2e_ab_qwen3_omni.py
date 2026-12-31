#!/usr/bin/env python3
"""End-to-end streaming A/B benchmark with audio_continuity metrics for Qwen3-Omni-30B-A3B-Instruct."""
import argparse
import asyncio
import hashlib
import json
import os
import statistics
import time

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import numpy as np
import soundfile as sf
import torch

from vllm_omni.benchmarks.audio_continuity import compute_continuity_stats
from vllm_omni.entrypoints.async_omni import AsyncOmni

MODEL_PATH = "/aic-efs/aic-infer/models/omni/Qwen3-Omni-30B-A3B-Instruct"
SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)

PROMPTS_TEXT = [
    "Explain in two short sentences why the sky looks blue during the day.",
    "Give me three practical tips for staying focused while reading a technical paper.",
    "Briefly describe how a transformer model processes a sentence.",
    "Tell me a short two-sentence fun fact about ocean currents.",
    "What is the difference between latency and throughput in serving systems? Answer briefly.",
    "Summarize in two sentences why caching improves computer performance.",
    "Explain in simple words what a Fourier transform does to an audio signal.",
    "Give two quick reasons why streaming audio synthesis improves user experience.",
]


def make_prompt(user_text: str) -> dict:
    return {
        "prompt": (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_text}<|im_end|>\n"
            "<|im_start|>assistant\n"
        ),
    }


async def run_one(async_omni: AsyncOmni, prompt: dict, request_id: str, wav_path: str | None) -> dict:
    t0 = time.perf_counter()
    first_text_ts = None
    first_audio_ts = None
    text_parts: list[str] = []
    audio_chunks: list[torch.Tensor] = []
    chunk_arrival_times_s: list[float] = []
    chunk_bytes: list[int] = []
    audio_list_consumed = 0
    sr = 24000

    async for out in async_omni.generate(
        prompt=prompt,
        request_id=request_id,
        sampling_params_list=None,
    ):
        now = time.perf_counter()
        if out.final_output_type == "text":
            if first_text_ts is None:
                first_text_ts = now
            text_parts.append(out.outputs[0].text)
        elif out.final_output_type == "audio":
            mm = out.outputs[0].multimodal_output
            if mm and "audio" in mm:
                if first_audio_ts is None:
                    first_audio_ts = now
                if "sr" in mm:
                    sv = mm["sr"]
                    sr = sv.item() if hasattr(sv, "item") else int(sv)
                data = mm["audio"]
                new_chunks: list[torch.Tensor] = []
                if isinstance(data, list):
                    new_chunks = data[audio_list_consumed:]
                    audio_list_consumed = len(data)
                elif isinstance(data, torch.Tensor):
                    new_chunks = [data]
                for c in new_chunks:
                    n_samp = int(c.numel())
                    if n_samp > 0:
                        audio_chunks.append(c)
                        chunk_arrival_times_s.append(now - t0)
                        chunk_bytes.append(n_samp * 2)

    t1 = time.perf_counter()
    wav = (
        torch.cat([c.float().detach().cpu().flatten() for c in audio_chunks]).numpy()
        if audio_chunks
        else np.zeros(0, dtype=np.float32)
    )
    wav_sha256 = None
    if wav_path and len(wav) > 0:
        sf.write(wav_path, wav, samplerate=sr, format="WAV", subtype="PCM_16")
        wav_sha256 = hashlib.sha256(open(wav_path, "rb").read()).hexdigest()

    cont = compute_continuity_stats(
        chunk_arrival_times_s,
        chunk_bytes,
        sample_rate=sr,
        sample_width=2,
        channels=1,
    )
    dur = len(wav) / sr if sr else 0.0
    e2e = t1 - t0
    return {
        "request_id": request_id,
        "ttft_s": round(first_text_ts - t0, 5) if first_text_ts else None,
        "audio_ttfp_s": round(first_audio_ts - t0, 5) if first_audio_ts else None,
        "e2e_s": round(e2e, 5),
        "audio_dur_s": round(dur, 4),
        "audio_rtf": round(e2e / dur, 4) if dur > 0 else None,
        "sample_rate": sr,
        "num_samples": int(len(wav)),
        "num_chunks": len(audio_chunks),
        "audio_underrun_s": round(cont.max_underrun_s, 6),
        "underrun_event_count": cont.underrun_event_count,
        "audio_continuity_ok": cont.is_continuous,
        "wav_sha256": wav_sha256,
        "text": "".join(text_parts),
        "wav_path": wav_path,
    }


def summarize_phase(results: list[dict], wall_s: float) -> dict:
    ttfts = [r["ttft_s"] for r in results if r["ttft_s"] is not None]
    ttfps = [r["audio_ttfp_s"] for r in results if r["audio_ttfp_s"] is not None]
    e2es = [r["e2e_s"] for r in results]
    underruns = [r["audio_underrun_s"] for r in results]
    total_dur = sum(r["audio_dur_s"] for r in results)
    cont_ok_rate = sum(1 for r in results if r["audio_continuity_ok"]) / len(results)
    return {
        "wall_s": round(wall_s, 4),
        "ttft_p50_ms": round(float(np.percentile(ttfts, 50)) * 1000, 2),
        "ttft_p100_ms": round(float(np.max(ttfts)) * 1000, 2),
        "audio_ttfp_p50_ms": round(float(np.percentile(ttfps, 50)) * 1000, 2),
        "audio_ttfp_p100_ms": round(float(np.max(ttfps)) * 1000, 2),
        "audio_ttfp_mean_ms": round(statistics.mean(ttfps) * 1000, 2),
        "e2e_p50_s": round(float(np.percentile(e2es, 50)), 4),
        "e2e_p100_s": round(float(np.max(e2es)), 4),
        "audio_underrun_p50_ms": round(float(np.percentile(underruns, 50)) * 1000, 3),
        "audio_underrun_p95_ms": round(float(np.percentile(underruns, 95)) * 1000, 3),
        "audio_underrun_max_ms": round(float(np.max(underruns)) * 1000, 3),
        "audio_continuity_ok_rate": round(cont_ok_rate, 4),
        "total_audio_dur_s": round(total_dur, 3),
        "aggregate_rtf_speed": round(total_dur / wall_s, 2) if wall_s > 0 else 0.0,
        "results": results,
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["baseline", "timemajor"])
    parser.add_argument("--deploy-config", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t_init0 = time.perf_counter()
    async_omni = AsyncOmni(
        model=MODEL_PATH,
        deploy_config=args.deploy_config,
        stage_init_timeout=300,
        log_stats=True,
    )
    init_s = time.perf_counter() - t_init0
    print(f"[{args.mode}] AsyncOmni initialized in {init_s:.2f}s", flush=True)

    try:
        w = await run_one(async_omni, make_prompt("Say hello briefly."), "warmup_0", None)
        print(
            f"[{args.mode}] Warmup: TTFP={w['audio_ttfp_s']*1000:.1f}ms e2e={w['e2e_s']:.3f}s "
            f"underrun={w['audio_underrun_s']*1000:.2f}ms ok={w['audio_continuity_ok']}",
            flush=True,
        )

        seq_results = []
        t_seq0 = time.perf_counter()
        for i in range(4):
            r = await run_one(
                async_omni,
                make_prompt(PROMPTS_TEXT[i]),
                f"seq_{i}",
                os.path.join(args.out_dir, f"{args.mode}_seq_{i}.wav"),
            )
            seq_results.append(r)
            print(
                f"[{args.mode}][seq_{i}] TTFT={r['ttft_s']*1000:.1f}ms TTFP={r['audio_ttfp_s']*1000:.1f}ms "
                f"e2e={r['e2e_s']:.3f}s dur={r['audio_dur_s']:.2f}s chunks={r['num_chunks']} "
                f"underrun={r['audio_underrun_s']*1000:.2f}ms ok={r['audio_continuity_ok']}",
                flush=True,
            )
        seq_wall = time.perf_counter() - t_seq0

        t_conc0 = time.perf_counter()
        conc_results = await asyncio.gather(
            *[
                run_one(async_omni, make_prompt(PROMPTS_TEXT[i]), f"conc_{i}", None)
                for i in range(8)
            ]
        )
        conc_wall = time.perf_counter() - t_conc0

        summary = {
            "mode": args.mode,
            "init_s": round(init_s, 3),
            "seq": summarize_phase(seq_results, seq_wall),
            "conc8": summarize_phase(conc_results, conc_wall),
        }
        out_json = os.path.join(args.out_dir, "summary_v2.json")
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[{args.mode}] DONE -> {out_json}", flush=True)
    finally:
        async_omni.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
