# PINGI experiment log

Every PINGI run, oldest first. **The checks are separate and must not be averaged. Do not average them.**
PINGI is paused: no next run is approved. Details are in [docs/FINDINGS.md](docs/FINDINGS.md).

Settings live in [configs/rl_presets.v1.json](configs/rl_presets.v1.json) and [configs/eval.v1.json](configs/eval.v1.json).

| ID | Date | Model | Backend | Settings | Manifest | Score | Cost | Decision |
|---|---|---|---|---|---|---|---|---|
| `smoke` | 2026-11-21 | Inkling-2-Mini, LoRA r32 | Tinker RL + local Docker | preset `smoke`, thinking `none`, 3 steps, 2x2 rollouts, Terminal-Bench 2.0 | none (infrastructure only) | steps passed 1, 0, 1 | ~$0.25 estimate | Infrastructure works. Not a benchmark. [docs/SMOKE.md](docs/SMOKE.md) |
| `pilot-train` | 2026-11-21 | Inkling-2-Mini, LoRA r32 | Tinker RL + Modal (`pingi`) | preset `pilot`, thinking `none`, lr 1e-5, temperature 0.8, 20 batches, 640 nominal rollouts | training mix: scale800-harbor + termgrade-train-harbor | completed, saved `final` | $18.73 Tinker, excl. Modal | Keep the checkpoint private. [docs/PILOT.md](docs/PILOT.md) |
| `eval-20` | 2026-11-22 | pilot `final` vs base Inkling-2-Mini | Tinker sampling + Modal | thinking `none`, temperature 0.0, 25 turns, 4096 tokens | [pilot-results/heldout_tasks.json](docs/pilot-results/heldout_tasks.json), 20 tasks | pilot 11/20, base 10/20 (+1 / -0) | not recorded separately | Small positive check. Not enough alone. |
| `eval-60` | 2026-11-27 | pilot `final` vs base Inkling-2-Mini | Tinker sampling + Modal | thinking `none`, temperature 0.0, 25 turns, 4096 tokens | [followup-eval/heldout_tasks.json](docs/followup-eval/heldout_tasks.json), 60 fresh tasks | pilot **23/60**, base **27/60** (+3 / -7) | not recorded separately | **Do not scale the pilot.** The gap is contract-writing, 9/30 vs 13/30. |
| `high-check` | 2026-11-28 | pilot `final` vs base Inkling-2-Mini | Tinker sampling + Modal | thinking `high`, temperature 0.0, 25 turns, 8192 tokens | [high-check/heldout_tasks.json](docs/high-check/heldout_tasks.json), the 10 disagreements from `eval-60` | high: pilot 1/10, base 0/10. Same 10 at `none`: 3/10, 7/10 | $0.35 Tinker, excl. Modal | Not a held-out score. Do not train a `high` pilot on this evidence. |
| `pw3n-qwen-20` | 2026-12-01 | Qwen3.8-27B-FP8 (base) | River inference + Modal | `reasoning_effort=none`, temperature 0.0, 25 turns, 4096 tokens | same 20 tasks as `eval-20` | Qwen **8/20**, base Inkling 10/20, pilot 11/20 | River + Modal, not recorded | Do not train a Qwen adapter from this table. [pw3n results](https://github.com/lyffseba/pw3n/blob/main/docs/RESULTS.md) |

## Not run

| ID | What | Status |
|---|---|---|
| `high` training pilot | Fresh RL from base with thinking `high` | Not started, not approved. Planning range ~$55-75 on Tinker plus Modal. |
| `mvp` / `full` | Larger `none` RL runs | Not started, not approved. |
| Stage 0 mining + SFT warmup | Trace mining on River or Modular, then SFT | Not run. |

## Known gaps

- Eval rows store scores, not trajectories, so the exact failure inside a lost task is not recorded.
- Eval telemetry counted zero `edit` calls, so the 0% edit-error rate says nothing about edits.
- W&B was disabled after a config-upload crash; metrics were logged locally.
