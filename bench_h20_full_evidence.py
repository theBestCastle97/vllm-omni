#!/usr/bin/env python3
"""Parity + P50/P100 CUDA-Graph latency + peak GPU memory A/B for Qwen3-Omni CodecStream."""
import json
import math
import time
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeCode2WavConfig

from vllm_omni.model_executor.models.qwen3_omni.codec_stream import CodecStream
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_code2wav import Qwen3OmniMoeCode2Wav

CKPT_DIR = "/aic-efs/aic-infer/models/omni/Qwen3-Omni-30B-A3B-Instruct"


def load_real_code2wav(*, dtype=torch.bfloat16, cudnn_benchmark=True, time_major_conv=True):
    raw_cfg = json.load(open(f"{CKPT_DIR}/config.json"))
    cfg = Qwen3OmniMoeCode2WavConfig(**raw_cfg["code2wav_config"])
    cfg._attn_implementation = "sdpa"
    extra = {
        "codec_fused_snake": True,
        "codec_time_major_conv": time_major_conv,
        "codec_cudnn_benchmark": cudnn_benchmark,
        "codec_cudnn_fp32_fallback": False,
    }
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=cfg, stage_connector_config={"extra": extra}),
        device_config=SimpleNamespace(device="cuda"),
    )
    model = Qwen3OmniMoeCode2Wav(vllm_config=vllm_config).to(device="cuda", dtype=dtype).eval()
    sd = load_file(f"{CKPT_DIR}/model-00015-of-00015.safetensors")
    weights = [(k, v) for k, v in sd.items() if k.startswith("code2wav.")]
    model.load_weights(weights)
    model.precompute_snake_caches()
    model.enable_time_major_conv()
    return model


def snr_db(ref: torch.Tensor, cand: torch.Tensor) -> float:
    ref_f = ref.float()
    err = ref_f - cand.float()
    return 10.0 * math.log10((ref_f.pow(2).sum().item() + 1e-12) / (err.pow(2).sum().item() + 1e-12))


def bench_percentiles(fn, warmup=25, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    arr = np.array(times)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p100": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
    }


@torch.inference_mode()
def measure_mode(time_major_conv: bool, batch_sizes=(1, 2, 3, 4, 6, 8)):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = load_real_code2wav(dtype=torch.bfloat16, cudnn_benchmark=True, time_major_conv=time_major_conv)
    mem_after_model = torch.cuda.memory_allocated() / 1024**2
    stream = CodecStream(capacity=64, first=4, steady=25)
    t0 = time.perf_counter()
    stream.warmup(model, batch_sizes=list(batch_sizes))
    torch.cuda.synchronize()
    warmup_s = time.perf_counter() - t0
    assert (stream._tm_decoder is not None) == time_major_conv
    mem_alloc_mb = torch.cuda.memory_allocated() / 1024**2
    mem_res_mb = torch.cuda.memory_reserved() / 1024**2
    peak_alloc_mb = torch.cuda.max_memory_allocated() / 1024**2
    peak_res_mb = torch.cuda.max_memory_reserved() / 1024**2

    latencies = {}
    for cold, T in ((True, 4), (False, 25)):
        for B in (1, 2, 4, 8):
            r = stream.graphs[cold, B]
            c = torch.randint(0, 2048, (B, 16, T), device="cuda", dtype=torch.long)
            sl = torch.arange(B, device="cuda")
            r.codes.copy_(c)
            r.slots.copy_(sl)
            r.starts.fill_(0 if cold else 4)
            latencies[f"cold={cold}_T={T}_B={B}"] = bench_percentiles(r.graph.replay)

    stream.reset()
    del stream, model
    torch.cuda.empty_cache()
    return {
        "time_major_conv": time_major_conv,
        "warmup_s": warmup_s,
        "mem_after_model_mb": mem_after_model,
        "mem_after_warmup_alloc_mb": mem_alloc_mb,
        "mem_after_warmup_reserved_mb": mem_res_mb,
        "peak_alloc_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
        "latencies": latencies,
    }


@torch.inference_mode()
def main():
    gen = torch.Generator(device="cuda").manual_seed(42)
    codes = torch.randint(0, 2048, (3, 16, 79), generator=gen, device="cuda", dtype=torch.long)
    m_fp32 = load_real_code2wav(dtype=torch.float32, cudnn_benchmark=False, time_major_conv=False)
    ref_fp32 = m_fp32(codes)
    del m_fp32
    torch.cuda.empty_cache()

    parity = {}
    for dt_name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16), ("fp16", torch.float16)):
        m = load_real_code2wav(dtype=dt, cudnn_benchmark=False, time_major_conv=True)
        s = CodecStream(capacity=8, first=4, steady=25)
        chunks = []
        start = 0
        for step, w in enumerate((4, 25, 25, 25)):
            perm = torch.tensor([2, 0, 1] if step % 2 else [0, 1, 2], device="cuda", dtype=torch.long)
            out = s.decode(m, codes[perm, :, start : start + w], perm, torch.full_like(perm, start), step == 0)
            assert s._tm_decoder is not None
            chunks.append(out[torch.argsort(perm)])
            start += w
        cat = torch.cat(chunks, dim=-1)
        parity[dt_name] = {
            "snr_vs_fp32_db": round(snr_db(ref_fp32, cat), 2),
            "max_abs_vs_fp32": float((cat.float() - ref_fp32).abs().max().item()),
        }
        del s, m
        torch.cuda.empty_cache()

    base = measure_mode(False)
    tm = measure_mode(True)
    result = {"parity": parity, "baseline": base, "timemajor": tm}
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
