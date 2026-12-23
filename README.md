# PR #12835 Verification Artifacts (Nemotron VoiceChat Duplex Native Talker)

This orphan branch preserves the unmodified artifacts from the matched 1x NVIDIA H20 before-vs-after runs reported in [vllm-project/vllm-omni#12835 (comment)](https://github.com/vllm-project/vllm-omni/pull/12835#issuecomment-7979619737):

- **Baseline (`results/baseline_main_74020ac/`)**: unpatched `main` @ `74020ac95d25`
- **PR Head (`results/pr_12835_37a78af/`)**: PR #12835 @ `37a78af6a261`

## Directory Layout

Each side (`baseline_main_74020ac` and `pr_12835_37a78af`) contains:

- `observer.jsonl`: Stage 1 `OmniARScheduler.schedule()` first-step records (`event="scheduler_first_step"`) and every `NemotronVoiceChatTalkerForConditionalGeneration._native_preprocess` span call (`event="talker_preprocess"`) across all 4 sessions (startup warmup + 3 client sessions). Each `req_id` embeds the base64-encoded client `session_id` between `duplex-s.` and `.e.0.r.stage0`.
- `combined.json`: Combined client summaries and Stage 1 observer summary.
- `server.log`: Server log for the run.
- `single_q_trial1/`, `single_q_trial2/`, `turn_taking_190/`:
  - `output.wav`: Final received client audio (22,050 Hz, 16-bit signed LE mono PCM), written as the exact concatenation of every `response.output_audio.delta` chunk in order (`sum(e["bytes"]) == len(raw_pcm_bytes)`). Slicing `output.wav` by each event's `bytes` reproduces the exact chunk bytes and per-chunk RMS recorded in `events.jsonl`.
  - `events.jsonl`: Timestamped (`mono_ts`, `wall_ts`) client event records, including every `response.output_audio.delta` (`chunk_idx`, `bytes`, `rms`) and `response.output_audio_transcript.delta` (`delta`).
  - `summary.json`: Per-session metadata (`session_id`, `stream_start_wall`, frame boundaries, transcript, summary metrics).

Also included for completeness:
- `verify_artifacts.py`: Zero-dependency Python 3 verifier that recomputes per-chunk RMS directly from `output.wav` + `events.jsonl`, checks transcript identity, and reproduces the Stage 1 span and client latency numbers.
- `bench_duplex.py`, `extract_turn_latencies.py`, `analyze_obs.py`, `observer/sitecustomize.py`: The exact benchmark/observer scripts used during the run.

## Session ID Mapping (Client Session ↔ Stage 1 `observer.jsonl`)

| Trial | Baseline `74020ac` `session_id` | PR #12835 `37a78af` `session_id` |
|---|---|---|
| Startup warmup | `duplex-2fc41dc99a1941c2b31cf26f115dbfa6` | `duplex-0ca43714de3045f5bf9c99ee9a0efbdc` |
| `single_q_trial1` | `duplex-7cd24e5772c746c080004621eebaebcc` | `duplex-6dc0b09cf33a4ed8bbc998f2046ac3c5` |
| `single_q_trial2` | `duplex-5b1c9b2961994a21bd18e5e8f326e766` | `duplex-a4839073e3f14218a33b756a53109fde` |
| `turn_taking_190` | `duplex-dd8a1e62e2f5458999d5e0c949f12e19` | `duplex-924dd5e33ad74979b624b5ce4d879376` |

## Reproduce Locally (No GPU / No Dependencies)

```bash
python3 verify_artifacts.py
```
