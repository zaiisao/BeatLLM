# BeatLLM context length causal audit

## Scope

Frozen Explore This, O2-250 and Qwen were evaluated on development recordings only. The main matched panel contains 59 recordings (50 ASAP, 4 Ballroom, 3 Candombe, 2 GuitarSet). A hash-selected 12-recording subset supports the more expensive interventions. The separate broader five-second panel contains 23 recordings. Small corpus groups and repeated development use limit generalization. No confirmation, independent test or GTZAN data were accessed.

The historical 30-second stitched comparison reported 63.96/57.34 beat/downbeat F50 for the original path and 72.04/68.71 for full encoding with local adaptation and generation. Those are whole-excerpt scores. The fixed-target experiments below score a five-second passage and cannot be subtracted directly from the stitched gain.

## Experimental contracts

We cached the projected five-second targets and reconstructed the native timestamp anchors. The content contrasts hold target embeddings, question tokens, destination anchors and, for the donor comparison, total token count fixed. Donors were chosen without model scores or annotations, matching auxiliary count and then projected norm. Tempo was not matched. Targets near the beginning, middle and end were tested on the fixed subset. The artificial zero and shuffle controls are exploratory.

The installed Qwen has 24 gated linear attention layers and 8 full attention layers. Linear layers carry convolutional and recurrent state. In the installed implementation the linear padding mask is batch dependent; masked conditions use duplicated batches of two. Changing masked input values had zero measured layerwise effect in the three-recording contract check. Removing those slots is a different operation: hidden states changed. Cached and full prefill top tokens agreed on three checks, but hidden values were not identical. These checks do not establish exact numerical invariance of all generation paths.

## Primary fixed passage results

| Condition | Beat F50 | Downbeat F50 | Strict validity |
|---|---:|---:|---:|
| Local adapter, ordinary five-second question (D0) | 70.25% | 62.14% | 100.0% |
| Global adapter, ordinary five-second question (D1) | 68.78% | 58.96% | 100.0% |
| Target only, interval question (B6) | 64.08% | 57.30% | 94.9% |
| Correct surrounding music, interval question (B4) | 65.80% | 46.60% | 66.1% |
| Unrelated surrounding music, interval question (B3) | 62.57% | 50.20% | 72.9% |

These are recording macro continuous-time scores on the opening passage. B4 minus B6 was +1.71 beat pp [−4.32, 7.46] and −10.70 downbeat pp [−18.71, −3.28]. B4 minus B3 was +3.23 beat pp [0.26, 6.72] and −3.60 downbeat pp [−10.89, 2.95]. D1 minus D0 was −1.48 beat pp [−2.95, −0.28] and −3.17 downbeat pp [−6.08, −0.90]. Intervals use 20,000 paired recording draws.

B4 minus B6 correct-target mean log probability was −0.0382 nats/token [−0.0603, −0.0182]. The B4 minus B3 difference was −0.0034 [−0.0125, 0.0055]. This supports a burden from the extended visible input and question distance for downbeats, without establishing that unrelated music is uniquely harmful. B6 minus D0 changes the question wording on the same target; the dedicated scope controls further separate that effect.


## Historical whole excerpt reference

The matched 59-recording historical results below use the original duration-specific paths and stitched windows. B uses full encoding with local adaptation and generation. C uses full encoding and adaptation with local generation. Source: [tracking summary](../overnight_rhythm_evidence/tracking_summary.json).

| Duration | Original beat / downbeat F50 | B beat / downbeat F50 | C beat / downbeat F50 |
|---|---:|---:|---:|
| 5 s | 67.46 / 58.01 | identical path | identical path |
| 10 s | 69.91 / 57.50 | 70.09 / 59.95 | — |
| 20 s | 67.61 / 55.49 | 70.29 / 63.16 | — |
| 30 s | 63.96 / 57.34 | 72.04 / 68.71 | 71.50 / 67.23 |

The new duration controls instead hold the 30-second encoder output fixed and vary how much of it is visible to Qwen.

## Interpretation

The strongest controlled evidence is for a combination of question scope, visible context and output history. The same target with an interval question loses 10.70 downbeat F50 points when correct surrounding music is added. Its correct-target mean log probability falls by 0.0382 nats per token [−0.0603, −0.0182]. Correct versus unrelated context improves beat F50 by 3.23 points [0.26, 6.72], but the downbeat difference is −3.60 [−10.89, 2.95]. Thus the data do not identify irrelevant music as the unique cause. Additional context also changes question distance and recurrent state.

On 12 recordings, a uniform rotary offset and a masked prefix showed no large average loss at the 30-second offset. A relative gap showed small, uncertain effects; some offsets changed individual outputs. Masking after the target before the question was harmful (B0 minus B6: −32.0 beat and −38.0 downbeat points). That intervention advances recurrent and convolutional state and moves the question, so it is not a pure physical length experiment. Numerical invariance and practical equivalence are not established.

Full adapter contextualization reduced opening F50 by 1.48 beat and 3.17 downbeat points. Blocking cross-window attention with local coordinates nearly reproduced the local projected values (mean frame absolute difference 0.00000015 over 72 blocks). Global coordinates and cross-window attention are distinct changes. The historical position readout was 33.31% for local versus 31.69% for global opening features; meter readout was 46.94% versus 48.98%. Frame cosine averaged 0.99954. Geometry distance did not predict the opening F50 changes clearly (Pearson r 0.03 for beat and −0.06 for downbeat, wide intervals). Geometry alone does not establish information loss.

On the 12-recording fixed short suffix, supplying correct history at 2.5 seconds improved beat F50 by 27.96 points [7.80, 50.43] and downbeat F50 by 52.78 [27.78, 77.78] versus self history. Displacing the last correct event reduced downbeat F50 by 31.94 points [−56.94, −9.72]. On the original full 30-second input, only four recordings were tested: at cuts of 5, 15 and 25 seconds, oracle versus own history improved mean correct-token log probability by 0.061, 0.095 and 0.329 nats/token, respectively. Free-generation beat changes were +18.0, +5.7 and +27.4 points; downbeat changes were −16.8, −3.0 and +17.3. Intervals are wide except for the late beat contrast. Correct history does not reliably remove the full-path deficit. Displacement effects on the first event can decay in later event likelihoods; the four recordings do not establish a general recovery time.

The same local input with an appended interval instruction changed beat/downbeat F50 by −3.22/−2.61 points on 12 recordings. On the original full input, the interval instruction changed target F50 by +6.68/+2.94 points, with intervals spanning zero, while target log probability fell 0.0385 nats/token. Scope effects depend on the wording and input path. The factorial interaction intervals include zero and do not establish additivity.

Strict grammar validity was 100% for D0 and D1, 94.9% for B6, 66.1% for B4 and 72.9% for B3. The final recoverable parser retains explicitly typed inline events, which the historical parser could lose. Strict-only scores count invalid outputs as zero. See TABLES.md and summary.json for F20/F50/F70, precision, recall, timing error, pooled and frame scores. Standalone and joint output agreement is in consistency_summary.json; B4 agreement was 86.42% for beats and 34.48% for downbeats.

The historical position readout was reconstructed from its existing 24 training crops and checked against all saved historical R4 predictions. No production weights or new model modules were trained. The diagnostic reconstruction uses historical training features; all new model evaluations use development recordings. The broader five-second regression replay matched 18 of 23 historical texts. The fresh original full-history control matched two of four historical texts, so it is a fresh within-run control rather than an exact reproduction of every historical generation.

A separate three-recording timing check from stored spectrograms measured 5.48 s for B4, 3.30 s for D0, 3.35 s for D1 and 3.30 s for B6 per targeted passage. These include feature extraction and generation, exclude model loading and waveform preprocessing, and are not stitched 30-second latency estimates. See cost.json for token counts and peak allocations.

## Decision

The evidence supports local generation and local adaptation as useful controls and suggests that visible context and output history both contribute. It does not identify a unique cause or yield an additive decomposition of the historical +8.09/+11.37 point whole-excerpt gain. A new local/global architecture is not justified by these results alone. The single next controlled check would compare the existing local and globally blocked adapter paths over the same stitched windows, with matching coordinates and generation budgets, and score metrical questions from those generated events. No new training is proposed or launched.

See [causal conclusions](CAUSAL_CONCLUSIONS.md), [tables](TABLES.md), [protocol](PROTOCOL.md), [execution](EXECUTION.md), [verification](verification.json) and [artifact hashes](SHA256SUMS).
