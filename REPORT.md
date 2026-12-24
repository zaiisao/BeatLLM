# Transformer versus TCN adapter

## Conclusion

At 6,000 updates, the TCN is better on the matched 30s panel at the 50ms
standalone endpoints: beat F1 is 0.744 versus 0.719 (+2.4 percentage points)
and downbeat F1 is 0.677 versus 0.664 (+1.3 points). The paired recording
bootstrap interval for beat is +0.2 to +4.5 points; the downbeat interval
(-1.4 to +4.2) includes zero. Joint beat and downbeat F1 are also higher by
1.5 and 3.1 points, with intervals that include zero.

The result does not carry over to 5s excerpts: TCN beat F1 is 3.0 points
lower while downbeat F1 is 2.6 points higher. TCN inference is slower on both
final panels (6.1% slower on 5s and 10.0% slower on 30s). The long-context
quality gain is promising but inconsistent across excerpt lengths and comes
without an efficiency gain. I do not recommend replacing the Transformer
adapter broadly on this evidence.

## Hypothesis and intervention

The experiment tests whether a residual dilated temporal convolution is a
better adapter contextualizer than the existing Transformer. The TCN has seven
width-256, kernel-3 convolutions with dilations 1, 2, 4, 8, 16, 32, and 64,
GELU, and symmetric padding. Its receptive field is 255 frames (about 5.1s).
Explore This's streams have different timestamps, so the TCN maps them onto a
50 Hz timeline with separate feature channels and a presence channel, then
samples contextualized outputs back at each original token coordinate.
Original projected tokens are retained through residual connections. This
alignment is part of the architectural intervention.

The Transformer remains unchanged and keeps its original state-dict names.
The arms differ only in contextualizer and output directory. Trainable
parameters: Transformer 3,139,066; TCN 3,135,226.

## Protocol and data

Both arms used the frozen Explore This fold-0 checkpoint, frozen Qwen3.5-9B at
revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, the same manifests, seed
20261207, AdamW (2e-5, weight decay 0.01), 50 warmup updates, cosine schedule,
gradient clipping at 1.0, one example per update, and response-only
cross-entropy. Checkpoints were saved every 250 updates. Each arm completed
6,000 updates from fresh initialization; no run was restarted.

The prepared manifests contain 507,812 training rows and 76,859 validation
rows, from 3,985 training and 571 validation recordings. Upstream BeatDataModule
excluded GTZAN. The reserved historical development panels contain 279 5s and
295 30s examples over the same 59 fold-0 recordings. All panel answers matched
the current annotation-derived targets; neither panel overlaps training.
GTZAN, independent test data, and confirmation data were untouched.

The planned 3,000-update evaluation was skipped to prioritize the final
6,000-update comparison. The requested 4,750-update evaluation was retained
as an intermediate checkpoint comparison.

## Checkpoint trajectory

Recording-macro standalone F1 at 50ms:

| Updates | Panel | Arm | Beat | Downbeat |
|---:|---:|---|---:|---:|
| 250 | 5s | Transformer | 0.205 | 0.094 |
| 250 | 5s | TCN | 0.315 | 0.090 |
| 1,000 | 5s | Transformer | 0.584 | 0.476 |
| 1,000 | 5s | TCN | 0.489 | 0.463 |
| 4,750 | 5s | Transformer | 0.649 | 0.533 |
| 4,750 | 5s | TCN | 0.651 | 0.566 |
| 6,000 | 5s | Transformer | 0.658 | 0.535 |
| 6,000 | 5s | TCN | 0.628 | 0.560 |
| 4,750 | 30s | Transformer | 0.721 | 0.662 |
| 4,750 | 30s | TCN | 0.758 | 0.687 |
| 6,000 | 30s | Transformer | 0.719 | 0.664 |
| 6,000 | 30s | TCN | 0.744 | 0.677 |

## Final 6,000-update detailed scores

Values are recording-macro `F1 / precision / recall / matched-event MAE in ms`.
Strict F50 is the same metric with invalid outputs assigned zero. Validity is
the share of examples with a strictly valid tracking response. `B` is the
standalone beat task, `D` standalone downbeat, and `J-B` / `J-D` the two event
types from joint tracking.

### 5s panel

| Arm | Task | N | 20ms | 50ms | 70ms | Strict F50 | Valid |
|---|---|---:|---|---|---|---:|---:|
| Transformer | B | 59 | .545/.562/.572/7.3 | .658/.684/.682/11.2 | .674/.700/.699/12.3 | .658 | 98.3% |
| Transformer | D | 57 | .457/.465/.483/7.1 | .535/.542/.569/10.1 | .557/.566/.591/11.2 | .535 | 100.0% |
| Transformer | J-B | 59 | .555/.561/.600/8.2 | .660/.669/.709/11.1 | .675/.685/.726/12.9 | .643 | 98.3% |
| Transformer | J-D | 57 | .419/.427/.433/8.4 | .511/.525/.525/12.4 | .545/.560/.557/14.8 | .494 | 98.3% |
| TCN | B | 59 | .508/.519/.535/8.3 | .628/.644/.656/12.6 | .643/.662/.669/13.7 | .628 | 100.0% |
| TCN | D | 57 | .454/.456/.477/7.3 | .560/.562/.588/11.4 | .578/.579/.606/12.4 | .560 | 100.0% |
| TCN | J-B | 59 | .510/.506/.552/8.0 | .637/.633/.692/13.3 | .654/.652/.709/14.4 | .631 | 98.3% |
| TCN | J-D | 57 | .383/.389/.391/8.6 | .478/.499/.484/13.7 | .493/.520/.496/15.1 | .474 | 98.3% |

### 30s panel

| Arm | Task | N | 20ms | 50ms | 70ms | Strict F50 | Valid |
|---|---|---:|---|---|---|---:|---:|
| Transformer | B | 59 | .608/.598/.648/8.2 | .719/.710/.766/11.6 | .734/.724/.780/12.5 | .659 | 91.5% |
| Transformer | D | 59 | .586/.574/.626/7.9 | .664/.649/.713/10.5 | .677/.662/.727/11.4 | .664 | 100.0% |
| Transformer | J-B | 59 | .624/.610/.665/8.1 | .730/.715/.777/11.3 | .748/.733/.795/12.6 | .714 | 98.3% |
| Transformer | J-D | 59 | .545/.553/.559/8.4 | .635/.645/.650/11.4 | .647/.657/.662/12.2 | .618 | 98.3% |
| TCN | B | 59 | .590/.588/.616/8.4 | .744/.742/.777/12.8 | .766/.765/.800/14.4 | .733 | 98.3% |
| TCN | D | 59 | .584/.573/.618/8.3 | .677/.665/.714/11.1 | .685/.675/.723/11.8 | .677 | 100.0% |
| TCN | J-B | 59 | .602/.591/.637/8.4 | .745/.733/.791/12.6 | .768/.756/.814/14.3 | .683 | 89.8% |
| TCN | J-D | 59 | .548/.562/.557/8.0 | .665/.681/.678/11.7 | .676/.692/.688/12.6 | .598 | 89.8% |

### Paired recording bootstrap at 50ms

TCN minus Transformer differences are in F1 points. Intervals are percentile
95% intervals from 20,000 paired recording resamples with seed 20261224.

| Panel | Endpoint | Difference | 95% interval |
|---|---|---:|---:|
| 5s | Standalone beat | -3.02 | [-9.61, +2.90] |
| 5s | Standalone downbeat | +2.56 | [-1.46, +6.65] |
| 5s | Joint beat | -2.30 | [-7.44, +2.52] |
| 5s | Joint downbeat | -3.32 | [-10.69, +3.95] |
| 30s | Standalone beat | +2.41 | [+0.25, +4.53] |
| 30s | Standalone downbeat | +1.25 | [-1.40, +4.17] |
| 30s | Joint beat | +1.48 | [-0.88, +3.78] |
| 30s | Joint downbeat | +3.05 | [-0.15, +6.16] |

On 30s standalone tracking, the point estimates satisfy the practical
threshold: beat improves by more than 2 points and downbeat does not decline.
The paired interval excludes zero for beat but not downbeat. The 5s panel
instead shows a 3-point beat regression. Together with slower inference, this
is not evidence for a general TCN replacement.

## Secondary QA results

Recording-macro values for 6,000-update predictions:

| Panel | Arm | Tempo exact / valid / MAE BPM | Beats-per-bar exact / valid / first / modal |
|---|---|---|---|
| 5s | Transformer | .132 / 1.000 / 29.543 | .224 / .959 / .531 / .531 |
| 5s | TCN | .170 / 1.000 / 32.734 | .245 / .959 / .571 / .571 |
| 30s | Transformer | .034 / 1.000 / 39.605 | .000 / .559 / .458 / .458 |
| 30s | TCN | .034 / 1.000 / 39.822 | .000 / .356 / .254 / .254 |

## Efficiency findings

Both fresh 6,000-update training runs used separate RTX A6000s. Full wall time,
including validation every 250 updates, was about 4h39m for Transformer and
4h46m for TCN: approximately 0.358 and 0.350 updates/s. Controlled update
benchmarks were 2.280s/update for the historical implementation and 2.293s
for current code, so cleanup did not explain the apparent slowdown. Checkpoint
validation passes account for much of the wall-time difference. Peak training
memory was about 45GB for each arm.

Final inference took 334.62s (5s Transformer) versus 355.00s (5s TCN), and
2,205.41s (30s Transformer) versus 2,426.86s (30s TCN). TCN was 6.1% slower on
5s and 10.0% slower on 30s. Each 30s evaluation used about 24.5GB on its
RTX A6000. The raw predictions cover all 279 and 295 panel examples,
respectively.

A separate verified code optimization reuses excerpt representations during
5s-window evaluation: a representative 5s case improved from 7.795s to
4.550s (1.71x), with 4/4 exact outputs and scores. A representative 30s case
changed from 20.102s to 19.950s (1.01x), with 3/3 exact. This is commit
`cef2b18`.

The historical runtime used Python 3.11.15, PyTorch 2.5.1+cu121, and
Transformers 5.12.1. The current training runtime used Python 3.10.20,
PyTorch 2.7.1+cu118, and Transformers 5.17.0. Both loaded Qwen weights in
BF16; current adapter/upstream features are FP32. A same-GPU prompt benchmark
was 7.486s historical vs 7.312s current with identical outputs. Version and
precision differences do not explain a current slowdown.

Both shared environments lacked `causal_conv1d` and
`flash-linear-attention`. An isolated FLA 0.5.0 test used a temporary
environment only. The causal-conv1d wheel failed to import on host GLIBC 2.31
(the wheel required GLIBC 2.32). FLA changed generated text or parsed events
on some examples, so it is not a verified quality-neutral improvement and
was not installed in the shared environment.

## Checks, limitations, and artifacts

The existing test suite passed (8 tests). Real-model preflight confirmed both
adapters train, generate, and preserve frozen encoder/LLM behavior. The
historical O2-250 checkpoint was not available in the searched artifact
directories, so that optional reproduction remains unverified. The completed
run used GPUs 0 and 1 for training, then GPUs 2 and 3 for the final 30s panel.

Training logs and matched prediction files are stored under
`runs/tcn-adapter/`; large model checkpoints are not committed. The final 30s
raw predictions and summaries are included alongside the earlier 5s and
4,750-update artifacts.
