# Development-only rhythm evidence

**Did tracking improve?** Yes. Full-context Explore This with five-second local adaptation and generation raised 30-second beat and downbeat F50 on the matched panel. It still trails native Viterbi on beats.

**Did Qwen provide unique timing?** No advantage was resolved. The historical C001 beat decoder gave better tight timing on the same fixed skeleton, at much lower measured inference cost.

**Which additional variable is best supported?** Beat position within a bar is recoverable in frozen Qwen states, but free answers were poor. The evidence remains accessible to a fitted readout. We cannot locate a single point where it disappears.

| Matched 30s path | Beat F50 | Downbeat F50 | Mean wall time |
|---|---:|---:|---:|
| Fresh full O2 | 63.96% | 57.34% | 22.03 s |
| Local re-encoding A | 68.95% | 57.88% | 12.00 s |
| Long encoder, local adapter B | 72.04% | 68.71% | 12.27 s |
| Long encoder, long adapter C | 71.50% | 67.23% | 12.07 s |
| Native Viterbi | 75.99% | 65.93% | 0.05 s |

Scores use 59 recordings. Wall times are a separate two-recording measurement starting from stored spectrograms, with model loading excluded. Native Viterbi has an external event decoder and is an engineering comparator.

## Decision

**Next experiment — a local adapter with compact global context.** Test one bounded continuation with local contextualization and a compact summary of long Explore This features. Preserve the native 50 Hz timestamp anchors, frozen encoder and Qwen, and the original tracking objective. Compare with ordinary continuation matched for training crops, target tokens, parameters and compute as closely as possible. Also retain B as the inference-only reference.

The proposed mechanism is that local adaptation preserves the useful long-encoder evidence without letting full-excerpt adapter attention dilute downbeat information. The matched B–A gain and C–B downbeat loss support this direction. The full-generation deficit also involves question scope, sequence length and Qwen positions, so the adapter cannot be assigned all of the blame. The range-instruction control changed results in both directions.

Stop after the single predeclared comparison. Require at least +2 percentage points on one 30s F50 endpoint, no more than 1 point loss on the other, no material short-form regression, and disclosed latency. Compare directly with B and native Viterbi. If the matched ordinary continuation performs similarly, or the global context fails to help under a fixed local generation path, stop this direction. No training or production promotion was performed here.

## Tracking and context

B versus fresh full O2 improved beat F50 by **8.09 pp** with a paired 95% interval of **[2.71, 13.67]** and 37 wins, 19 losses, 3 ties. Downbeat improved **11.37 pp [5.08, 17.70]** with 39 wins, 17 losses, 3 ties. Against fresh A, B gained **3.09 pp [1.05, 5.14]** and **10.83 pp [6.81, 15.06]**. C lost **1.48 pp [−2.72, −0.31]** downbeat versus B. The beat change was −0.54 pp [−1.23, 0.10].

B versus native was −3.94 pp [−7.00, −1.03] for beats and +2.78 pp [−1.13, 7.06] for downbeats. This is a practical lead over full O2, with no demonstrated new ceiling over native decoding. At 10s, B minus fresh was +0.17 / +2.45 pp. At 20s it was +2.68 / +7.67 pp. The 5s sliced and original adapter inputs and outputs were exactly identical on all 59 recordings. Short-form point estimates pass the safeguard, although the 10s intervals do not rule out a loss worse than 1 pp.

B encodes the entire excerpt once, slices the aligned streams, adapts each window independently and merges only Qwen-generated events. It receives no native list, external tracker or labels. Windows have one-second overlap, midpoint ownership and local timestamp rebasing. C instead adapts the full excerpt before slicing projected tokens. D uses the original full-excerpt prompt and generation. The physical alignment audit verified identical spectrogram samples and whole-interval slicing on three fixed examples. A and B can have different Subgrid support because encoder context changes. B and C share opening coordinates and prompt construction while projected values differ. Interior C tokens retain their full-context adapter states.

The opening comparison uses 59 identical starts and a common reference in [0, 5). Two recordings had an extra boundary reference event on the long crop. Both are retained in the common-reference analysis, with short- and long-reference sensitivities saved. The O2 minus native context-gain difference was −10.25 pp [−17.63, −3.24] for beats and −3.91 pp [−13.64, 6.67] for downbeats. The matched range instruction gave C 67.56 / 50.52 and D 68.20 / 59.85 beat/downbeat F50. D emitted 22 events outside the requested range. This does not isolate Qwen attention from prompt, position or generation effects.

Strict validity was 86.44% for full O2 and 96.61% for B. Invalid rows scored zero in the strict-only analysis, giving 55.12 / 50.93 versus 70.52 / 66.83 F50. Recoverable-score improvements therefore include output-format effects. At 30s, B had 682 missing beats, 1,186 insertions and 346 matched event-type errors. Full O2 had 1,376, 906 and 426 respectively. B missed 37 of 158 reference beats within 100 ms of a seam and 645 of 3,316 elsewhere. These descriptive counts do not establish autoregressive causation.

Standalone and joint B F50 differed by 0.33 pp for beats and 2.12 pp for downbeats. Their list agreement was 89.46% and 76.68% F50, and 112 standalone downbeats lacked a standalone beat match within 50 ms. Similar aggregate scores do not imply identical lists. Full O2 standalone scored 67.61 / 62.35 against joint 63.96 / 57.34.

## Timing evidence

On the native skeleton, the historical local O2 correction reproduced 1,657 moved events out of 3,396. Beat F20 rose from 53.57 to 63.27 and downbeat F20 from 44.52 to 55.88. F50 moved only from 75.99 / 65.93 to 76.13 / 66.12. This is primarily timing correction on an existing event list.

The same-window, valid-support C001 control reached **70.43 / 61.31 F20** and **77.50 / 67.22 F50**. O2 minus C001 was −7.16 pp [−9.07, −5.23] for beat F20 and −5.43 pp [−7.57, −3.38] for downbeat F20. C001 also improved F50 relative to O2 by 1.36 / 1.10 pp. Its beat-only logits retime both native labels without changing them. The comparison also holds for the O2 joint and reconciled standalone skeletons. C001 is a previously trained 3.06M-parameter decoder, and its historical checkpoint was selected on development data. Its declared folds 1–7 training and fold-0 development split are documented in the proposal and run configuration. The original training schedule could not be recovered for an independent row-level check.

The dense Grid activation is a tatum-phase proxy. The Subgrid posterior is sparse on valid candidate frames. Off-support scores are exploratory and perform poorly. Neither establishes a Qwen-specific gain. Constant shifts and 1,000 within-recording displacement permutations are reported in the tables and raw summaries. Boundaries and collisions are rejected without changing event counts or labels. Fixed broad-match residuals, rescued and spoiled events, frame-rounded sensitivity, displacement distributions and corpus contrasts are saved in the dense and timing summaries.

## Additional musical variables

The upstream state mapping was checked for all 280 states, including zero-based flattening, one-based phase, deterministic successors, mask inclusion and transition normalization. At 30s, valid Subgrid support covered 4.76% of frames. On that support, beat/downbeat AP was 0.656 / 0.569. At annotated beats in complete bars, raw meter accuracy was 80.96%, below the always-four baseline of 83.10%. Position accuracy was 78.15% on those beat sites. These are label-site diagnostics, not free predictions.

On 24 train and 24 disjoint development crops, a fixed linear position readout reached 50.52% recording-macro accuracy at Qwen layer 24 versus 31.20% for time alone. The paired gain was 19.32 pp [7.98, 30.99]. Adapter output reached 33.07%, and raw Subgrid 37.75%. Layer 16 circular phase error was 0.155 cycles versus 0.231 for time alone. These probes show accessibility under a fitted readout. They do not show spontaneous use or prove a loss of information in another coordinate system. Raw Grid and Subgrid sites use nearest valid times, with median development offsets of 260 and 100 ms respectively.

Free fixed-digit position accuracy was only 3/24, versus 12/24 from deterministic native or O2 events. Meter accuracy was 20/24, equal to the always-four baseline. The tempo-change answer was stable on 22/24 targets, and free accuracy also reached 22/24. Constrained single-token scoring did not improve these results. The most useful missing supervision is a well-defined, independently checked beat ordinal and complete-bar boundary target for free answer evaluation. Existing beat/downbeat annotations support derived targets only in complete bars. No independent subdivision or time-signature denominator labels were available.

Tempo has a separate signal. Grid-derived local tempo had 21.53 BPM mean absolute error on the 59 long crops. On the 24-crop QA panel, free tempo MAE was 23.81 BPM, versus 9.32 for deterministic O2 events. On 12 matched recipients, zeroing all music increased tempo MAE by 30.49 BPM [14.45, 45.94]. Zeroing Transformer or Subgrid reduced modal-bar accuracy on that subset. Grid neutralization did not. These interventions are off-distribution and preserve timestamps and projection biases.

Naturally matched different-target donors were available for only one of 12 recipients under the fixed matching rules, and same-target donors for two. The exploratory marginal transplant covered four different and eleven same predicted-meter donors. It preserved beat-state mass to numerical precision but changed downbeat mass and left hidden and other streams unchanged. Other streams can still encode the original answer. Donor-following evidence was inconclusive. Full bar-list exact accuracy was 1/24 for free Qwen versus 10/24 for native and 9/24 for O2 event calculation.

## Scope and uncertainty

The 236 development rows comprise the same 59 recordings at 5, 10, 20 and 30 seconds. The 30s corpus counts are 50 ASAP, 4 Ballroom, 3 Candombe and 2 GuitarSet. All comparisons are exploratory after repeated historical development use. Small corpus intervals are unstable. The ASAP-only beat gain versus fresh was 5.21 pp [−0.02, 10.48] and the downbeat gain was 11.99 pp [4.91, 19.01]. The two GuitarSet examples had a −2.06 pp mean downbeat change. Leave-one-corpus-out and non-ASAP results are saved.

A filename-based ASAP composition proxy gave 27 clusters across the full panel, with other corpora kept as recording clusters. The B versus fresh intervals became [0.86, 14.13] and [6.30, 18.26] pp. No explicit work IDs were available. This sensitivity cannot remove all composition dependence.

The primary metrics are recording-macro continuous-time scores with inclusive 20/50/70 ms tolerance. Matching maximizes cardinality then minimizes total absolute error. The historical parser and both-empty convention are preserved. Pooled, strict-only, frame-rounded and unrounded extraction results are separate. Paired intervals use 20,000 recording-cluster bootstrap draws with seed 20261223. No independent test, confirmation or GTZAN data were accessed. No model checkpoint was modified.

## Evidence and reproduction

[Detailed tables](TABLES.md) · [Feature and label inventory](FEATURES.md) · [Historical evidence](HISTORY.md) · [Protocol](protocol.json) · [Provenance](provenance.json) · [Execution and failure ledger](EXECUTION.md)

The raw generations, per-recording scores, paired contrasts, probe predictions, controls, source hashes and verification results are in this directory. The [runner README](../../research/overnight-rhythm-evidence/README.md) gives the CPU rescore, GPU resume and source-verification commands. Stop repeating timestamp compression, generic latent infusion, question-conditioned retrieval and structured teacher-forcing campaigns without evidence of a new mechanism.
