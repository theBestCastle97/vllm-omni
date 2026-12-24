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

Also included for offline verification:
- `utterance_annotations.json`: Per-burst spoken utterance boundaries, WAV/receive timestamps, and spoken text across all 6 existing clips (with `turn_taking_190` also independently confirmed via Whisper large-v3/small by `@twu3202`), explicitly flagging the missing audible Turn 1 greeting in `pr_12835_37a78af/turn_taking_190/output.wav` (`max_rms=0.00073` across chunks `0..109`).
- `verify_artifacts.py`: Zero-dependency Python 3 verifier that recomputes per-chunk RMS directly from `output.wav` + `events.jsonl`, verifies every annotated burst boundary, aligns comparisons by `turn_id` (`greeting` / `recipe_reply`), flags missing audible turns, and reproduces the Stage 1 span and client latency tables.
- `bench_duplex.py`, `extract_turn_latencies.py`, `analyze_obs.py`, `observer/sitecustomize.py`: The exact benchmark/observer scripts used during the run.

## Spoken-Turn Alignment Across All 6 Existing Clips

| Trial | Spoken Turn | Baseline `74020ac` Chunks (Recv Time) | PR #12835 `37a78af` Chunks (Recv Time) | Notes |
|---|---|---|---|---|
| `single_q_trial1` | Greeting (`"Hi! How can..."`) | `21–33` (`4.712–5.673 s`) | `21–33` (`1.829–2.796 s`) | Same spoken greeting cut off on user speech |
| `single_q_trial1` | Recipe reply (`"I can give you a simple recipe..."`) | `60–77` (`7.834–9.198 s`) | `60–94` (`4.958–7.667 s`) | Same start at chunk 60; baseline trailing clause stays `< 0.005` RMS (`0.00279`) |
| `single_q_trial2` | Greeting (`"Hi!"`) | `22–28` (`4.790–5.269 s`) | `21–29` (`1.829–2.470 s`) | Same spoken greeting |
| `single_q_trial2` | Recipe reply (`"I can give you a simple recipe."` / `"Would you like that?"`) | `59–77` (`7.752–9.189 s`), `86–94` (`9.912–10.550 s`) | `60–78` (`4.951–6.387 s`), `90–98` (`7.347–7.989 s`) | Same two-clause reply |
| `turn_taking_190` | Turn 1 greeting (`"Hello! How can I help you today?"`) | `35–40` (`"Hello"`), `51–63` (`"How can I help you today?"`) | **No audible greeting** (`max RMS 0.00073` across `0–109`) | Greeting text emitted at `2.203 s`; flagged separately, excluded from latency comparison |
| `turn_taking_190` | Turn 2 recipe reply (`"Yes, I can share a simple chocolate chip recipe if you'd like."`) | `109–150` (`11.752–15.030 s`) | `110–117` (`"Yes"`, `8.949–9.510 s`), `128–162` (rest, `10.388–13.110 s`) | Both start with spoken `"Yes"`; timing comparison scoped to this reply |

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
