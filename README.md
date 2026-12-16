# PINGI

PINGI adapts [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) to the [`pi`](https://pi.dev/) coding-agent tool loop (`read`, `bash`, `edit`, `write`) with agentic RL on Tinker and Harbor tasks.

**Status: paused.** The saved `none` pilot is behind base Inkling on 60 fresh tasks, 23/60 vs 27/60. No next run is approved and no weights are published.

| | |
|---|---|
| Experiment log | [EXPERIMENTS.md](EXPERIMENTS.md) |
| Findings | [docs/FINDINGS.md](docs/FINDINGS.md) |
| Next-run rules | [docs/NEXT_RUN.md](docs/NEXT_RUN.md) |
| Run configs | [configs/](configs/) (`rl_presets.v1.json`, `eval.v1.json`) |
| Hub | [xai Space](https://huggingface.co/spaces/lyffseba/xai) |
| Scores | [huggingface.co/lyffseba/pingi](https://huggingface.co/lyffseba/pingi) |
| Qwen column | [lyffseba/pw3n](https://github.com/lyffseba/pw3n) |

## Results (separate checks, do not average)

| Check | Date | Result |
|---|---|---|
| 20 held-out tasks, thinking `none` | 2026-11-22 | pilot 11/20, base 10/20 |
| 60 fresh tasks, thinking `none` | 2026-11-27 | pilot 23/60, base 27/60 |
| 10 disagreements, thinking `high` | 2026-11-28 | both worse than at `none` |
| Qwen3.8-27B on the same 20 (pw3n) | 2026-12-01 | Qwen 8/20 |

## Development

```bash
uv sync --extra dev
uv run --extra dev pytest -q
uv run --extra dev ruff check src tests
```

Tests make no paid API calls; the action-pin check reads public GitHub tags. CI runs the same two commands on `ubuntu-24.04`.

## Setup for a future run (not approved)

Keys are listed in [.env.example](.env.example). Never commit `.env`. Training and eval commands spend Tinker and Modal money and have no spending cap, so they need an approved budget first. See [docs/NEXT_RUN.md](docs/NEXT_RUN.md), [docs/PILOT.md](docs/PILOT.md) and [docs/INFRA.md](docs/INFRA.md).

## More docs

[Benchmarks](docs/BENCHMARKS.md) · [Smoke run](docs/SMOKE.md) · [60-task check](docs/followup-eval/README.md) · [High-thinking check](docs/high-check/README.md)
