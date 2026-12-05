# BeatLLM final methodological investigation: completion addendum

Date: 2026-12-05. This addendum completes and supersedes the interim status
notes in [`BeatLLM_S3_model_improvement_consolidated_20261204.md`](BeatLLM_S3_model_improvement_consolidated_20261204.md).
The matched C0/C1/C2 training and full evaluations are complete. No process
from this investigation remains active. All evaluation used authorized
development data; confirmation, GTZAN, and independent evaluation data remain
sealed.

## Historical evidence and metric provenance

The historical S1 relational values `.349` and `.412` came from the same
1,178 raw responses and targets. Historical normalized full-string equality
scored 412/1,178 (task macro `.349`); the current task-aware scorer accepts
numeric/time tolerances and compound answers and scores 487/1,178 (task macro
`.412`). Predictions are identical. This is a scoring-definition change,
concentrated in count, first/last, nearest, and local-tempo tasks.

For 39 held-out compositions, regenerated S1 step-2,000 predictions score
2/39 under exact timestamp equality and 6/39 under ±50 ms timing tolerance
with the correct label. Four additional hits are 20 ms offsets. Historical
row-level predictions were not preserved, so the metric difference is
reproducible but prediction identity cannot be verified. Step 6,000 scores
9/39 at ±50 ms; its paired interval includes zero versus step 2,000.

The old reported operand gain from roughly 22% to 86% could not be reconciled
to a preserved manifest, raw predictions, or exact operand-construction
procedure. It remains unverified. The historical D_001 result is verifiable
but narrow: Qwen 3.5 9B scored 50% and the 27B snapshot 89.5% on a supplied-
boundary same-bar task, using greedy no-thinking generation and a 128-token
limit. This does not establish a larger-model advantage on other operations
or audio alignment. The broader historical reconciliation is in
[`consolidated_scientific_review_20261201.md`](consolidated_scientific_review_20261201.md).

## Frozen-Qwen reasoning and direct continuous estimation

On the same authorized QA questions, frozen Qwen 3.5 9B task-macro accuracy
is `.506` with complete oracle event lists, `.580` with question-selected
operands, and `.605` when the operation is stated explicitly. Operand
selection itself simplifies or can reveal parts of the operation: selecting
events in an interval exposes interval membership, while supplying bounding
downbeats simplifies bar membership. These are symbolic-operation tests,
not tests of musical retrieval. Qwen passes the answer-expression control
63/63, so oracle failures are not formatting failures. Numeric tempo and
beats-per-bar computation remain weak even with oracle events.

S1 step 6,000 directly predicts overall tempo correctly on 50/163 questions
(`.307`), up from 31/163 (`.190`) at step 2,000; the recording-paired gain
is `.117` [`.049`, `.184`]. This exceeds Qwen computing overall tempo from
oracle event text (`.055`) or textual Explore This, CNN, and S1 events
(`.025`–`.043`). Deterministic calculation from predicted events is stronger:
Explore This threshold `.583`, Viterbi `.564`, CNN `.503`, and S1 events
`.485`. For beats per complete bar, direct S1 is `.500`, Qwen from oracle
event text `.359`, while deterministic Explore This threshold and Viterbi
reach `.603` and `.641`. Direct audio-conditioned BeatLLM therefore has a
complementary estimation capability relative to frozen-Qwen text arithmetic,
but does not beat the deterministic conventional event pipeline on these
tempo metrics. These results do not support forcing all questions through
discrete event lists.

Full same-question outputs are in
[`combined_scores.json`](../../runs/phase5_final/qa_access/combined_scores.json),
paired estimates in
[`combined_paired_bootstrap.json`](../../runs/phase5_final/qa_access/combined_paired_bootstrap.json),
and deterministic controls in
[`deterministic_sidecar_scores.json`](../../runs/phase5_final/qa_access/deterministic_sidecar_scores.json).

## Matched C0/C1/C2 training and direct QA

All three arms used 500 updates from S1 cumulative step 6,000, restored
optimizer state, a fixed schedule, frozen Explore This and Qwen, common
training recordings and event replay, and no development answers in training.
C0 trains direct answers; C1 trains separate evidence and direct-answer
tasks; C2 trains evidence followed by the answer and retains direct-answer
tasks. Endpoint checkpoints:
[`C0`](../../runs/phase5_final/evidence/C0_direct/step-006500.pt),
[`C1`](../../runs/phase5_final/evidence/C1_separate/step-006500.pt),
[`C2`](../../runs/phase5_final/evidence/C2_evidence_first/step-006500.pt).

Total supervised response targets including EOS were 14,922 tokens in C0,
18,568 in C1, and 19,506 in C2. C1 receives 24.4% more supervised target
tokens than C0; C2 receives 30.7% more than C0 and 5.0% more than C1. These
counts include evidence-only targets where applicable; the audit did not
equalize final-answer tokens separately. Operand/query example counts for
C1/C2 are matched, but total target-token exposure and loss contributions
are not. Consequently, a C2 advantage cannot be attributed only to
evidence-first ordering.

| Arm | Relational task macro | Held-out paraphrase task macro | Composition at ±50 ms |
| --- | ---: | ---: | ---: |
| S1 step 6,000 | .389 | .550 | 9/39 |
| C0 direct | .403 | .550 | 8/39 |
| C1 separate evidence | .401 | .546 | 9/39 |
| C2 evidence-first | .428 | .559 | 8/39 |

C0 versus S1 relational change is +.014 (recording-cluster 95% CI [−.001,
+.028]); C1 is +.012 [−.006, +.030]. C2 improves +.039 [+.021, +.057]. C2
also exceeds C0 by +.025 [+.010, +.040] and C1 by +.027 [+.009, +.045] on
the same panel. Paraphrase changes are small and uncertain; C2 does not
improve the 39-example composition panel. This is a genuine C2 panel gain,
but not a clean estimate of the ordering effect because target-token exposure
differs.

C2 task-level changes versus S1 are mixed: beats-between-downbeats +.138,
first-after +.050, local tempo +.075, same-bar +.075, and
last-before-is-downbeat +.050; compare-tempo is −.034 and tempo-trend −.037.
The gain is not limited to the two task families used for operand supervision.
Scores, paired intervals, and row-level predictions are in
[`c_arms_common_qa_scores.json`](../../runs/phase5_final/evidence/c_arms_common_qa_scores.json).

## Event-generation outcomes

The event panel contains 829 outputs on 170 matched recording crops. C0/C1
use the fixed panel; C2 reuses its previously completed identical event
panel. C2's real event output is
[`eval_ram/event_raw.jsonl`](../../runs/phase5_final/evidence/C2_evidence_first/eval_ram/event_raw.jsonl);
the zero-row `event_raw.jsonl` in its later QA/evidence bundle is only the
intentional `/dev/null` placeholder and was not scored. The reported F scores
use decoded integer-frame event lists matched
within 20, 50, or 70 ms. They are not an independent continuous-time metric
calculation.

| Arm | Standalone beat F20/F50/F70 | Standalone downbeat F20/F50/F70 | Joint beat F20/F50/F70 | Joint downbeat F20/F50/F70 |
| --- | --- | --- | --- | --- |
| S1 step 6,000 | .719/.786/.802 | .654/.695/.711 | .748/.802/.820 | .635/.673/.697 |
| C0 direct | .718/.782/.807 | .664/.707/.722 | .730/.787/.807 | .617/.664/.683 |
| C1 separate | .698/.772/.803 | .655/.703/.712 | .721/.782/.805 | .636/.682/.700 |
| C2 evidence-first | .703/.781/.808 | .672/.717/.730 | .698/.767/.793 | .599/.643/.668 |

C2's standalone downbeat F50 gain over S1 is +.022 [+.002, +.045], but joint
beat F50 falls −.034 [−.059, −.012] and joint downbeat F50 falls −.030
[−.062, +.002]. C2 has more joint-event omissions/additions at 50 ms: 381/368
beat events versus S1's 302/305, and 159/116 downbeats versus 129/133. Exact
standalone-to-joint agreement is .288 for C2 beats and .229 for downbeats,
versus .318 and .271 for S1. Standalone downbeats fall within two frames of
a standalone beat on .841 of C2 crops versus .859 for S1. C0/C1 show no
reliable event improvement over S1. The standalone downbeat gain in C2 comes
with weaker joint event generation.

Global output validity/EOS/truncation rates are 98.1%/98.3%/1.7% for C0,
99.3%/99.3%/0.7% for C1, and 98.6%/98.7%/1.3% for C2. The per-task
decomposition, event counts, missing/additional events, timing, and
cross-question consistency are in
[`c_arms_event_decomposition.json`](../../runs/phase5_final/evidence/c_arms_event_decomposition.json).
Recording-paired comparisons are in
[`c0_vs_s1_event.json`](../../runs/phase5_final/evidence/c0_vs_s1_event.json),
[`c1_vs_s1_event.json`](../../runs/phase5_final/evidence/c1_vs_s1_event.json),
[`c2_vs_s1_event.json`](../../runs/phase5_final/evidence/c2_vs_s1_event.json),
and [`c1_vs_c0_event.json`](../../runs/phase5_final/evidence/c1_vs_c0_event.json).

## Evidence retrieval and computation

On the same 120 first-after and 94 compare-tempo evidence-panel questions,
direct-answer accuracy for C0/C1/C2/S1 step 6,000 is 80.0/76.7/79.2/74.2%
for first-after, and 33.0/34.0/29.8/31.9% for compare-tempo. C2 answers
drop to 38.3% and 20.2% under the evidence-first prompt. The large first-after
gap on the same questions locates a failure in C2's evidence-first generation
path rather than a general inability to answer directly.

Evidence retrieval is weak in both C1 and C2. Neither produces an exact
reference operand array on any row. Event F1 is .061/.103 for C1 and .076/.084
for C2 (first-after/compare-tempo). C1 evidence-only outputs terminate on
94.2%/90.4% of rows, with 5.8%/9.6% truncation. C2 evidence-plus-answer
outputs terminate on 60.8%/63.8%, with 39.2%/36.2% truncation. Valid JSON
arrays frequently contain unusable time-range strings or unrequested event
feature dictionaries, so JSON parseability overstates operand retrieval.

Deterministic computation from generated evidence is possible on only part of
the panel. On that subset C1 gets 3/69 first-after and 0/12 tempo comparisons
correct. C2 gets 45/66 first-after and 4/18 tempo comparisons correct. On the
same 66 first-after rows where C2 evidence is computationally usable, direct
C2 answers get 54/66 correct, evidence-derived answers 45/66, and generated
evidence-plus-answer outputs 43/66. This subset is selective. C2 has zero
exact evidence matches, so answer accuracy conditioned on exact evidence is
undefined.

A bounded evidence-prefix intervention tested 16 prompts per task (one
duplicate per task, or 15 distinct examples). First-after accuracy was 10/16
with oracle operands, 5/16 with deliberately altered operands, and 9/16 for
ordinary direct answers on those prompts. Tempo-comparison accuracy was 3/16,
2/16, and 5/16, respectively. Changing evidence changed the continuation in
60% of first-after and 33% of tempo examples, but did not yield reliable
correct computation. This small diagnostic shows some first-after evidence
sensitivity while leaving retrieval and arithmetic as separate failure
sources; it does not demonstrate robust evidence use.

Raw evidence, scoring, and intervention outputs are under
[`C1 evidence outputs`](../../runs/phase5_final/evidence/C1_separate/eval_ram_qaevidence/),
[`C2 evidence outputs`](../../runs/phase5_final/evidence/C2_evidence_first/eval_ram_qaevidence/),
and [`prefix_interventions_32.jsonl`](../../runs/phase5_final/evidence/C2_evidence_first/eval_ram_qaevidence/prefix_interventions_32.jsonl).

## Cost, interpretation, and recommendation

Each 500-update arm took about 3,880 seconds under three-way concurrency,
with 20.47 GiB peak allocated and 25.35–26.09 GiB peak reserved GPU memory.
Full event and direct QA evaluation took about 40–47 minutes per C0/C1 arm;
C1's evidence panel added about seven minutes. C2's QA/evidence run took
about 34 minutes, reusing its earlier event output. The verified RAM Qwen
snapshot loads in 2–3 seconds. Most evaluation wall time is per-question
autoregressive decoding, not checkpoint loading.

The evidence does not support a single cause for remaining errors. Rhythmic
information is accessible enough for useful direct answers and strong probes,
but C1/C2 do not retrieve operands in the expected compact structure. C2's
direct relational gain does not repair that retrieval path; its evidence-first
answer path is badly affected by operand errors and truncation. Numerical
computation remains weak in tempo comparisons even when a usable operand
sequence exists. C2 target-token exposure also prevents attributing its
relational gain to evidence-first ordering alone.

* **Evidence-first supervision:** do not extend the current C2 recipe. Its
  evidence retrieval, termination, and evidence-conditioned answers are too
  poor. A strictly token-matched C1/C2 ordering test is optional future work,
  not a prerequisite for independent evaluation.
* **Question-conditioned access:** question-first ordering is a plausible
  lightweight diagnostic because musical tokens precede the question in the
  existing interface, but it was not run here. Current results do not isolate
  ordering as the cause; do not make it a candidate prerequisite.
* **More ordinary CE:** the fixed 4,000-update S1 continuation already shows
  a useful but mixed scaling trade-off. Stop before independent evaluation;
  another arbitrary continuation is not justified.
* **Unified candidate:** retain S1 step 6,000 as the development candidate
  for its stronger joint-event generation and direct overall-tempo estimate.
  Keep S1 step 2,000 as a relationally stronger alternate and reference. Do
  not promote C2: its relational QA is higher, but joint event generation,
  evidence retrieval, and composition results are weaker.
* **Before independent evaluation:** no further experiment is necessary.
  Proceed with the existing candidate and baseline set under the fixed
  evaluation protocol, keeping independent data sealed until then.

Workstreams A and B, S1 scaling, prior objective closures, and factorized
serialization screening are documented in the consolidated report and linked
historical review. A question-first matched training run, token-matched
C1/C2 replication, and new 27B evaluation remain unrun proposals, not active
experiments.
