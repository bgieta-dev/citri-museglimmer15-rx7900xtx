# What the Qwen4 engine has that the Glimmer engine lacks

Compared: `citri-qwen4-rx7900xtx` at `001f2f5` (0.1.4) with this engine at `efd718a` (core 0.1.5). Read from source and history, not run on a GPU. Items upstream Glimmer already tried and rejected (see `optimization-plan.md`) are left out.

## Transferable

| Item | Qwen4 commits | State here | Value |
|---|---|---|---|
| Prompt remainders run on their own schedules (powers of two, down to 2 rows) instead of a padded full batch | `f1b739e`, `6d9b415`, `e6ea759`, `9c7399e`, `aa4f415` | A remainder of 64-511 tokens is padded to 512 and costs a full batch; under 64 it runs as 8-row passes | Agent turns and segment ends; nothing on full batches. Plan P4 |

Nothing else found that is both missing here and applicable.

## Already present here

| Qwen4 | Here |
|---|---|
| Client disconnect keeps the model and session (`ce45e4b`) | The core keeps the graphs; the Muse prompt cache still reset the session on an abort during prefill (plan A2, fixed here) |
| GPU submissions release the GVL, SSE keepalive (`4dd3d65`) | `compute.c` `rb_thread_call_without_gvl`; keepalive is in the core |
| Arenas staged in cached system memory (`d84ae84`, `a975770`) | `src/compute.c` prefers host-cached memory |
| Inputs uploaded with one barrier pair (`36db7c0`) | `citri_inputs` |
| Device state allocated at startup (`ce8098c`) | `MusePromptCache#allocate` |
| Checkpoint thinning, parked sessions, save/restore (`446456c`, `77daf56`) | Core `PromptCache` |
| Prompt progress, draft counts in timings (`0ac5204`, `9f1ac76`) | Core timings, `record_drafts` |
| Images encoded only when prefill reaches them (`baf3def`) | `Images#encode` |

## Not transferable

| Qwen4 | Why |
|---|---|
| Delta prefill two tokens at a time (`2fe4cbe`) | Staging trick for the DeltaNet recurrence; Muse Glimmer has no such recurrence |
| 4096-row batches (`68baf34`) | Muse keeps sliding-window rings with 512 positions of slack (`RING_SLACK`); plan estimates no gain for a compute-bound projection path |
| Packed Q8 mixer-down, FFN plans, sparse/routed/MoE kernels | Qwen4 layers; Muse Glimmer is dense with its own tensors and int8 matrix kernels |
| Adaptive DFlash2 window | Rejected upstream for Glimmer (changes every output, +1%) |
| LangFix, looped adapters, rotary-position truncation (`d21ecfb`) | Model-specific; Muse positions are consecutive |
