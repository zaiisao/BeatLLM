# TCN full-context inference comparison

## Result

Processing the TCN over the complete 30s feature sequence before slicing local
Qwen prompts did not improve tracking. At step 6,000, standalone beat F1 at
50ms fell by 2.06 points and joint beat F1 fell by 2.23 points. Downbeat F1
was essentially unchanged for standalone tracking (-0.08 points) and lower
for joint tracking (-2.85 points). The 4,750 checkpoint shows the same
pattern: no positive change on standalone endpoints and a 2.68-point joint
downbeat regression.

The boundary analysis also does not support the convolution-boundary
hypothesis. At 6,000 updates, gains within 0.5s of internal adapter-window
edges were no larger than gains away from those edges. All paired
near-minus-away intervals include zero; the 4,750 analysis is similar.

## Protocol and implementation

A (baseline) used the existing saved 30/5/5 predictions. B (full context)
encoded the exact same 59-recording, 30s panel, ran the same frozen TCN once
on all 30s features, sliced its existing contextualized outputs into the
unchanged five-second Qwen windows, and rebased timestamps after adapter
processing. Qwen windows retained their one-second overlap, generation
settings, prompt templates, parser, and midpoint event ownership. Only the
adapter context span changed for tracking requests.

Both checkpoints were evaluated: 4,750 and 6,000 updates. Checks confirmed
identical record metadata, crop coordinates, request keys, Qwen window spans,
and ownership intervals in A and B. The full-excerpt tempo and beats-per-bar
outputs, which were not intended to change, matched exactly for all 59
recordings at both checkpoints. No training ran. GTZAN and independent test
data were untouched.

The production change is limited to `beatllm/model.py` and
`scripts/inference.py`: one method slices already-produced adapter outputs,
and an opt-in argument selects full-excerpt adapter context. The default
30/5/5 path remains unchanged.

## Matched 50ms results

F1 values are recording-macro. Paired differences are B minus A in percentage
points, with percentile 95% intervals from 20,000 paired recording resamples
(seed 20261224). Strict F50 assigns zero to invalid responses.

| Checkpoint | Task | A → B F1 | Difference [95% CI] | Strict F50 A → B | Valid output A → B |
|---:|---|---:|---:|---:|---:|
| 4,750 | Standalone beat | .7581 → .7446 | -1.35 [-2.48, -0.24] | .7581 → .7446 | 100.0% → 100.0% |
| 4,750 | Standalone downbeat | .6872 → .6807 | -0.65 [-2.67, +1.18] | .6872 → .6807 | 100.0% → 100.0% |
| 4,750 | Joint beat | .7415 → .7419 | +0.04 [-1.54, +1.65] | .6764 → .7013 | 89.8% → 93.2% |
| 4,750 | Joint downbeat | .6616 → .6347 | -2.68 [-5.73, +0.25] | .5969 → .5944 | 89.8% → 93.2% |
| 6,000 | Standalone beat | .7436 → .7230 | -2.06 [-3.79, -0.36] | .7333 → .7143 | 98.3% → 98.3% |
| 6,000 | Standalone downbeat | .6767 → .6759 | -0.08 [-1.89, +1.70] | .6767 → .6759 | 100.0% → 100.0% |
| 6,000 | Joint beat | .7451 → .7228 | -2.23 [-3.91, -0.61] | .6832 → .6824 | 89.8% → 93.2% |
| 6,000 | Joint downbeat | .6652 → .6367 | -2.85 [-5.21, -0.64] | .5981 → .6009 | 89.8% → 93.2% |

The complete matched table is in
[`runs/tcn-adapter/tcn/contextualization-comparison.csv`](runs/tcn-adapter/tcn/contextualization-comparison.csv).
It contains baseline and full-context F1, precision, recall, and matched-event
MAE at 20, 50, and 70ms, paired differences and intervals, strict F1,
validity, and boundary-zone scores for both checkpoints.

## Window-boundary analysis

Boundary events are within 0.5s of any internal start or end of a 5s adapter
window. F1 changes below are B minus A in percentage points. `Near − away`
compares the per-recording changes in the two regions.

| Checkpoint | Task | Near Δ | Away Δ | Near − away Δ [95% CI] |
|---:|---|---:|---:|---:|
| 4,750 | Beat | -1.62 | -1.36 | -0.26 [-1.66, +1.18] |
| 4,750 | Downbeat | -0.57 | -1.09 | +0.51 [-2.51, +3.38] |
| 4,750 | Joint beat | -0.18 | +1.12 | -1.30 [-3.76, +1.14] |
| 4,750 | Joint downbeat | -2.96 | -3.25 | +0.29 [-3.94, +4.18] |
| 6,000 | Beat | -1.73 | -2.13 | +0.40 [-1.24, +2.07] |
| 6,000 | Downbeat | +0.53 | -0.38 | +0.91 [-2.10, +4.00] |
| 6,000 | Joint beat | -1.25 | -1.57 | +0.31 [-1.93, +2.65] |
| 6,000 | Joint downbeat | -3.35 | -2.55 | -0.80 [-6.17, +4.11] |

There is no reliable concentration of improvement near prior window edges.
For standalone beat at step 6,000, performance dropped both near and away from
boundaries. The boundary-region intervals are wide, especially for downbeats,
so this panel cannot rule out small local effects.

## Runtime and memory

| Checkpoint | A 30/5/5 | B 30/30/5 | Change |
|---:|---:|---:|---:|
| 4,750 | 2,298.26s | 2,265.57s | -1.4% |
| 6,000 | 2,426.86s | 2,506.12s | +3.3% |

Five-second Qwen generation dominates the runtime; full adapter context did
not yield a consistent speed gain. During B, `nvidia-smi` sampled peak usage
at 24,495 MiB on GPU 2 (step 4,750) and 24,494 MiB on GPU 3 (step 6,000).
Previous A runs were also about 24.5GB, with no material memory difference.

## Artifacts and checks

Raw B predictions and score summaries are saved as:

- `runs/tcn-adapter/tcn/evaluation/step-004750-30s-full-context.jsonl`
- `runs/tcn-adapter/tcn/evaluation/step-004750-30s-full-context.summary.json`
- `runs/tcn-adapter/tcn/evaluation/step-006000-30s-full-context.jsonl`
- `runs/tcn-adapter/tcn/evaluation/step-006000-30s-full-context.summary.json`

Each prediction file has 295 rows over the matched 59 recordings. The focused
existing test suite passed (8 tests), the full-context output-slicing smoke
check passed, and `git diff --check` passed. A repository-root pytest scan
also found unrelated untracked vendor tests under `research/`; those were not
part of the focused suite.
