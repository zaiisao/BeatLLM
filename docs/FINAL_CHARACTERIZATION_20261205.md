  # BeatLLM final characterization — 2026-12-05
  
  This report closes the bounded development-only checks requested before the final evaluation protocol. It does not reopen training objectives or select a new checkpoint. It predates the subsequent Fatcat recovery of C_001 predictions; the later recovery, continuous-time rescore, and paired comparison are recorded in `RESULT_LEDGER_20261205.md` and `RESOURCE_RECOVERY_AUDIT_20261205.md` and supersede only its C_001-unavailable statement. All new inference used the authorized fold-0 development panel; confirmation and GTZAN were not accessed. The independent-evaluation set was not opened before the protocol freeze.
  
  ## Decision
  
  Keep **S1 step 6,000** as the primary candidate. Preserve S1 step 2,000 and C2 step 6,500 as secondary references. The common-score comparison favors S1-6k on joint event generation and direct tempo; C2's small QA leads are uncertain and accompany lower joint event scores. No development result justifies changing the candidate.
  
  The feature controls show strong inference sensitivity to Transformer and Subgrid inputs, and little sensitivity to Grid inputs, but they are zero-input interventions on a trained full model. They do not establish matched architectural contributions. No stream-specific training ablation is warranted unless the paper intends to make causal claims about individual streams.
  
  ## Common development-panel scoring
  
  Existing outputs for six systems were re-scored on the same 829-row manifest, with original annotation timestamps and the continuous-time evaluator for events, plus the shared task-aware recoverable QA scorer. This avoids comparing historical integer-frame event scores to continuous-time scores.
  
  | System | Standalone beat F50 | Standalone downbeat F50 | Joint beat F50 | Joint downbeat F50 | Beats/bar QA | Overall-tempo QA |
  |---|---:|---:|---:|---:|---:|---:|
  | S1 step 6,000 | .788 | .694 | **.802** | **.672** | .500 | **.307** |
  | S1 step 2,000 | .772 | .707 | .769 | .639 | .500 | .190 |
  | D_003 step 2,500 | .710 | .672 | .709 | .554 | .487 | .245 |
  | C2 step 6,500 | .783 | **.717** | .768 | .642 | **.526** | .325 |
  | Specialized T0 step 1,000 | .772 | .419 | .741 | .177 | .301 | .135 |
  | Specialized T2 step 1,000 | .758 | .703 | .739 | .579 | .494 | .282 |
  
  Each event score is the recording-macro F1 at 50 ms on 170 crops per event task. QA uses 156 beats-per-complete-bar and 163 overall-tempo questions. The common-score artifact also reports F20/F70, pooled metrics, precision/recall, timing error, strict formatting, termination, task-aware QA tolerance, numerical errors, and recording-paired intervals.
  
  S1-6k versus S1-2k improves joint beat F50 by .034 (95% recording-bootstrap CI [.011, .057]) and joint downbeat by .033 ([-.004, .069]). Overall-tempo QA improves by .117 ([.043, .190]); beats-per-bar QA is unchanged. C2 versus S1-6k is +.026 on beats-per-bar QA ([-.019, .071]) and +.018 on overall tempo ([-.043, .080]), while joint beat is −.034 ([-.059, −.012]) and joint downbeat is −.030 ([-.062, .002]). Thus C2's QA differences are not reliable on this panel, while S1-6k retains stronger joint event generation.
  
  For the broader same-question QA panel, the frozen-Qwen and deterministic baselines remain distinct from the 829-row event panel above. On 163 overall-tempo questions, direct S1-6k is .307 (50/163) versus .190 (31/163) for S1-2k; Qwen from oracle event text is .055, while deterministic calculation from Explore This threshold and Viterbi events is .583 and .564. Deterministic CNN and S1 event-list calculations are .503 and .485. On beats-per-complete-bar, direct S1 is .500, Qwen from oracle event text .359, and deterministic Explore This threshold/Viterbi .603/.641. Thus continuous audio-conditioned answering is complementary to textual symbolic calculation, but the deterministic event pipeline remains stronger on these two operations. See runs/phase5_final/qa_access/combined_scores.json, combined_paired_bootstrap.json, and deterministic_sidecar_scores.json. These are common-question development results, not independent validation.
  
  C_001's preserved report gives integer-frame F50 .830 for its update-500 temporal CNN on 170 crops and .778 for BeatLLM-1k. Those historical results remain separate: the CNN checkpoint/raw logits are absent from the reconstructed S3 workspace, so they could not be rescored against original continuous timestamps or this common protocol. Do not claim BeatLLM tracking superiority over C_001. See research/results/C001_20261201.md and research/results/C001_reference_baselines.md.
  
  ## Historical B_002 initialization result
  
  B_002 remains completed and was not rerun. Under its matched 1,000-update beat-list-only schedule, random initialization (B0) scored recoverable macro F50 .689 on beat-list→beats; DeSTA V2 initialization (B1) scored .568, with B1−B0 −.121 (95% paired CI [−.177, −.065]). Joint beat F50 was .484 versus .193 (−.292 [−.353, −.232]); downbeat differences were inconclusive. This is a one-seed, finite-budget result for that corrected-anchor schedule only; it does not establish a general initialization advantage. Source: research/results/PhaseIV_consolidated_closeout_20261203.md and its linked paired artifact.
  
  ## Workstream 1 — Feature-stream removal
  
  The fixed S1-6k model, adapter, anchors, timestamps, remaining streams, prompts, and decoding settings were held constant. One stream's cached feature values were replaced by zeros while its time coordinates, slots, validity mask, and stream identity were retained. This is an **inference-sensitivity control**, not a matched architectural ablation. The panel had 829 rows and 170 recordings; all inputs were 5-second crops.
  
  | Condition | Standalone beat F50 | Standalone downbeat F50 | Joint beat F50 | Joint downbeat F50 | Beats/bar QA | Overall-tempo QA |
  |---|---:|---:|---:|---:|---:|---:|
  | S1-6k full input | .788 | .694 | .802 | .672 | .500 | .307 |
  | Zero Transformer | .365 | .589 | .250 | .195 | .308 task-aware (.179 exact) | .049 |
  | Zero Grid | .776 | .701 | .807 | .685 | .513 | .307 |
  | Zero Subgrid | .727 | .418 | .761 | .216 | .308 | .227 |
  
  Paired F50 changes versus S1-6k (recording bootstrap, 20,000 draws, seed 20261205):
  
  | Removed stream | Beat list | Downbeat list | Joint beat | Joint downbeat |
  |---|---:|---:|---:|---:|
  | Transformer | −.422 [−.470, −.375] | −.105 [−.144, −.067] | −.552 [−.605, −.498] | −.477 [−.539, −.416] |
  | Grid | −.011 [−.027, .000] | +.007 [−.011, .026] | +.005 [−.008, .018] | +.013 [−.007, .035] |
  | Subgrid | −.060 [−.095, −.026] | −.276 [−.334, −.218] | −.042 [−.068, −.016] | −.456 [−.517, −.396] |
  
  Direction and substantial size of the Transformer/Subgrid effects persist at 20 and 70 ms. Grid intervals include zero. Removing Transformer also reduced task-aware QA by .192 for beats-per-bar (95% CI [−.276, −.115]) and .258 for overall tempo ([−.331, −.184]). Removing Grid changed those QA scores by +.013 ([-.019, .051]) and .000 ([-.031, .031]). Removing Subgrid changed them by −.192 ([-.269, −.115]) and −.080 ([-.147, −.012]).
  
  The event counts support the same reading. At 50 ms, zeroing Transformer yielded 1,401 joint beat predictions versus 1,736 references, with 1,255 misses and 920 additional events; joint downbeats were 234 versus 469, with 388 misses and 153 additional events. Zeroing Subgrid yielded 1,853 joint beats (343 misses, 460 additions) but only .216 joint-downbeat F50, with 343 misses and 376 additions. Zeroing Grid left joint F50 near the full model. Timing MAE, counts, exact-count rates, F20/F70 intervals, and raw rows are preserved in runs/final_characterization/stream_removal/analysis.json and the three zero_*.summary.json files.
  
  Every condition completed without truncation. EOS rates were 100% for Transformer and Subgrid removal and 99.0% for Grid removal; strict-validity rates were 87.3%, 100%, and 99.0%, respectively. Summed generation time was 1,283–1,322 seconds per condition, with median latency 0.98–1.18 s and p90 3.14–3.35 s. Peak allocated memory was 18.02 GiB per run on the S3 A6000. The full run took about 66 minutes. These metrics characterize the current interface; zeroing is an out-of-distribution intervention and cannot prove that a trained model without Grid would perform the same.
  
  No matched architecture training was done. The current paper can describe the combined representation and, if useful, report these sensitivity results in supplementary material. Avoid causal per-stream claims.
  
  ## Workstream 2 — Longer context
  
  The fixed development manifest has 829 rows, all exactly 5.0 seconds. Later implementation verification freshly extracted and compared Explore This features and temporal assembly on 10-, 20-, and 30-second authorized crops. The selected S1-6000 predictive-quality panel remains five seconds; longer-context quality and length generalization are separate research questions. This dated artifact/cache inventory is not a statement that the implementation lacks variable-duration support.
  
  The S1 config fixes excerpt_seconds: 5, 50 Hz crop-relative anchors, and V2 coordinates. The frozen Qwen config advertises 262,144 positions; the adapter constructor has a max_frames=2000 setting that is not enforced in its forward pass. Those static limits do not validate longer-context extraction, positional behavior, attention cost, or generation. No longer-context predictions, latency, memory, omissions, or localized QA were measured. Do not retrain to address this missing data. Restrict paper claims to the evaluated 5-second crops and list longer-context robustness as future validation.
  
  ## Workstream 3 — C_002 soft-posterior text
  
  The proposal was run as a bounded inference-only comparison on the same 170 crops × three event-list questions (510 rows): Qwen 3.5 9B received either a serialized 280-state Subgrid posterior table, threshold-decoded event text, or no event evidence. Deterministic threshold, Viterbi, and row-wise posterior-argmax outputs and direct S1-6k outputs were scored against the same original annotations. Prompts excluded targets. Qwen used the pinned local snapshot, BF16, greedy/no-thinking decoding, and a 256-token budget. Maximum posterior prompt length was 685 tokens.
  
  | System/condition | Beat-list F50 | Downbeat-list F50 | Joint beat F50 | Joint downbeat F50 |
  |---|---:|---:|---:|---:|
  | S1-6k direct | .788 | .694 | .802 | .672 |
  | Qwen, threshold-event text | .799 | .668 | .799 | .668 |
  | Qwen, soft-posterior table (recoverable punctuation) | .648 | .674 | .542 | .580 |
  | Qwen, question only | .000 | .012 | .000 | .012 |
  | Deterministic threshold | .799 | .668 | .799 | .668 |
  | Deterministic Viterbi | **.807** | .690 | **.807** | .690 |
  | Deterministic posterior row-wise argmax | .787 | .690 | .787 | .690 |
  
  Hard-event text reproduced the threshold decoder's event lists on all 510 rows under recoverable parsing. Its paired F50 differences versus S1-6k were small and uncertain: beat list +.011 (95% CI [−.021, .043]), downbeat list −.026 ([-.062, .011]), joint beat −.004 ([-.034, .024]), and joint downbeat −.004 ([-.042, .034]). The Viterbi decoder was strongest on beat F50; S1 remains competitive on joint downbeat and supplies QA capabilities.
  
  Qwen's posterior-table output was weaker than deterministic decoding of those same posterior rows. Against S1-6k, posterior-table F50 changes were −.139 ([-.184, −.094]) for beat list, −.020 ([-.057, .016]) for downbeat list, −.260 ([-.308, −.213]) for joint beat, and −.092 ([-.144, −.038]) for joint downbeat. In 164/170 joint responses, Qwen used a space (1.22 B) rather than the strict parser's colon (1.22: B). The scorer preserves the original strict-validity rate (48.6% overall) and separately normalizes that punctuation-only variant for recoverable event scoring. The hard-text condition had 37.1% strict validity overall but was fully recoverable against the decoder list. All three Qwen conditions terminated on every row, with no truncation; this is not a termination failure.
  
  Mean input/output tokens were 508/28.7 for posterior tables, 145/47.2 for hard event text, and 68/2.0 for question-only. Summed generation latency was 555, 803, and 43 seconds, respectively; median latency was .90, 1.63, and .08 seconds. The posterior table uses more input tokens, yet Qwen does not recover the deterministic argmax events reliably (exact recoverable reproduction 40.98%). The question-only prior returns no events. These findings show that the text interface affects event output; they do **not** show that continuous features contain more musical information. No donor-pair grounding claim is made.
  
  ## Protocol and paper placement
  
  The frozen evaluation protocol is in research/phase5_final/FINAL_EVALUATION_PROTOCOL_20261205.md; its SHA-256 is recorded in the adjacent .freeze.json. The independent set remains unopened: no pre-existing eligible independent manifest, audio, or independent feature cache was found in the S3 workspace. The external E_002 gate remains unresolved; its preserved proposal cites GTZAN exclusion, Ballroom overlap, and unresolved benchmark/audio provenance and permissions. No external benchmark inference was run. Confirmation and GTZAN remain sealed.
  
  Use the common event/QA comparison, selected S1-6k and fixed-decoding settings in the main development tables, with paired uncertainty. Keep feature-stream sensitivity, C_002, C2, historical initialization results, and evaluator reconciliation in the supplement. Keep C_001's integer-frame score clearly separated from the new continuous-time metrics. Longer-context results, matched stream-training ablations, and any missing C_001 common re-score belong in limitations or future work.
  
  No training, checkpoint updates, backbone changes, dependency installs, or file cleanup occurred in this characterization. The pre-existing research working tree was already dirty; it was preserved as the historical snapshot.
