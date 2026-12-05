# BeatLLM scientific review: C_001, A_004, and F_full

Date: 2026-12-01  
Scope: Evidence synthesis of preserved reports, code, configurations, and caches. No training, inference, GPU work, or sealed-data access was done for this report. Results are development-only, primarily on the repeatedly used 170-crop fold-0 panel. Confirmation, GTZAN, and independent test data remain sealed.

## Executive summary

C_001 is a compact supervised temporal CNN trained on frozen Explore This features. On the fixed 170-crop development panel, selected update 500 scores better than archived BeatLLM-1k at canonical integer-frame F20/F50/F70 (.784/.830/.844 vs .733/.778/.799), and better than official Explore This Viterbi (.705/.804/.826). C_001 has higher recall and fewer missed events; BeatLLM has fewer exact-count errors. BeatLLM also has some correctly matched events missed by both specialist outputs. These are selected-development results, not held-out generalization. Annotation matching also treats one reference pulse interpretation as the target; plausible metrical ambiguity can make apparent false positives or misses ambiguous. Report both precision and recall: the CNN's higher F50 comes with recall .883 vs .816 for BeatLLM at 50 ms and fewer unmatched outputs, but event matching alone does not diagnose perceptual or musical correctness.

This is not a clean decoder-only comparison. C_001 aligns Grid and Subgrid vectors to their actual timestamps. Historical BeatLLM-1k attached those vectors to early Transformer frame timestamps due to an indexing defect. A CPU audit of the 170 crop caches found all 850 Grid vectors and 2,059/2,067 Subgrid vectors displaced by more than 20 ms; mean absolute displacement was 2.46 s for Grid and 2.3723 s for Subgrid. This confounds decoder and temporal layout, but does not invalidate the C_001 system result.

F_full demonstrates exact current legacy-source versus new-library replay of the historical checkpoint under the historical layout: all compared intermediate tensors and generated token IDs matched across 170 crops. It does not reproduce 33 of the 170 originally archived strings. The cause remains unresolved because original Qwen weight hashes and complete runtime versions are missing.

The defensible BeatLLM evidence is that a frozen Qwen plus trainable adapter can generate input-dependent beat lists and answer some short questions from continuous specialist features. Broad rhythmic reasoning, reliable meter structure, superiority to native decoding, and added value over a conventional-decoder-plus-LLM pipeline are not established. The strongest broad multitask checkpoint is a distinct DeSTA V1 10k checkpoint, not the BeatLLM event-list model.

Priority: run a matched temporal-layout continuation and compare direct continuous access against a strong structured-text pipeline. The key question is whether correctly time-aligned continuous musical features give a frozen LLM useful counterfactually grounded, instruction-conditioned abilities beyond what a conventional decoder can render as text.

## 1. C_001 technical description

### Architecture and tensor path

Each five-second crop has a Transformer tensor of shape [250,1024] at 50 Hz, Grid [5,101], and variable Subgrid [S,536] (S=7–18 in checked caches). The Transformer contains four 256-channel feature chunks. Each chunk has an affine LayerNorm, followed by a 1024-channel LayerNorm. Grid and Subgrid have separate affine LayerNorms. LayerNorm scale/bias initialize to 1/0.

Grid and Subgrid are linearly interpolated using their own crop-relative timestamps onto the 250 Transformer frame timestamps. Values clamp to the first/last source vector beyond the source endpoints. There is no zero-filling or fixed-count padding of sparse Subgrid rows; the valid cached rows are used to build a dense sequence after interpolation.

Tensor trace:

    Transformer [B,250,1024] -- chunk LayerNorms + full LayerNorm --┐
    Grid [B,5,101] -- LayerNorm + timestamp interpolation ----------+--> concat [B,250,1661]
    Subgrid [B,S,536] -- LayerNorm + timestamp interpolation -------┘
    transpose [B,1661,250]
    Conv1d 1661->192, kernel 9, padding 4; GELU
    Conv1d 192->192, kernel 5, padding 2; GELU
    Conv1d 192->1, kernel 1
    logits [B,250] -> sigmoid threshold .5 -> greedy 12-frame suppression

The trainable parameter count is 3,060,475. The local CNN receptive field is 13 frame positions, or 260 ms by sample-count convention (240 ms between first and last centers), on top of contextualized frozen upstream features. PyTorch Conv1d reset initializes weights with kaiming_uniform_(a=sqrt(5)); equivalently each weight is uniform on [-1/sqrt(fan_in), +1/sqrt(fan_in)]. Biases use the same fan-in bound. LayerNorms initialize with unit scale and zero bias. Seed 271127 was set before construction.

C_001 learns fresh beat logits from normalized Transformer, Grid, and Subgrid features. It does not just adjust the final native scalar beat probabilities, though Grid/Subgrid include probabilistic state information. It is constrained by information retained in the frozen encoder. C_001 has no prompt, language generation, timestamp parser, or EOS handling.

### Targets, optimization, selection

Targets are binary frame labels with positive values at nearest 20-ms beat frames. Loss is weighted BCE-with-logits, positive weight 23.6111. AdamW uses LR 1e-4, weight decay .01, batch size 1, 30-update warmup and cosine decay to zero by update 1,000, gradient clipping at 1.0. The run consumed 1,000 presentations and 1,000 distinct recording-crop pairs across 550 recordings (250 presentations per corpus). The update loop elapsed counter was 20.15 sec at update 1,000 on GPU2; PyTorch-reported peak was 71 MiB. This is not compute-equivalent to autoregressive Qwen training.

Milestones were 0, 250, 500, 750, 1,000. Update 500 was chosen by predeclared macro F50 at fixed sigmoid threshold .5 on the same 170-crop development panel. Threshold .35 is sensitivity analysis, not the chosen operating point. No threshold or postprocessing parameter was optimized on the panel. Inference thresholds at .5 and greedily keeps the strongest event, suppressing candidates within 12 frames (240 ms). The frame output is sorted and in-range by construction.

Sources: research/results/C001_20261201.md; research/proposals/C_001.yaml; beatllm/conventional.py; research/C001_RUNNER.md.

## 2. Fairness of the three-system comparison

| Property | BeatLLM-1k | C_001 update 500 | Explore This Viterbi |
|---|---|---|---|
| Frozen upstream | Explore This fold 0; Qwen3.5-9B frozen | Same Explore This fold 0; no Qwen | Same Explore This fold 0 |
| Input | Transformer, Grid, Subgrid, timestamp text, instruction | Transformer, Grid, Subgrid | 280-state Subgrid posterior |
| Temporal alignment | Frame at 50 Hz; auxiliary timestamps wrong in historical prompt | Actual cached times; Grid/Subgrid interpolated to each frame | Native Subgrid coordinates |
| Output resolution | Frame/text anchors every 20 ms; aux tokens misplaced | 20-ms beat logits | Native sparse posterior event coordinates |
| Trainable count | 3,139,066 adapter | 3,060,475 CNN | No additional task-specific decoder parameters |
| Total system size | Exact combined count unavailable; includes frozen Qwen and Explore This | Exact combined count unavailable; includes frozen Explore This | Explore This count not reported in this comparison |
| Exposure | 1,000 five-sec presentations, 1,000 crop pairs, 550 recordings | Same fixed schedule/exposure | No new training |
| Updates / objective | 1,000; autoregressive timestamp-string cross entropy | 1,000; weighted frame BCE | Native trained upstream; decoder applied here |
| Training compute | Historical run: 3.62 h RTX A6000 | Loop counter 20.15 sec GPU2, <=71 MiB measured PyTorch peak | None for this evaluation |
| Inference/context | Greedy Qwen, max 256 output tokens; five-second crop | Temporal CNN on five-second crop | Structured decode of same five-second crop |
| Postprocessing | Parse, sort, unique, recover timestamps | .5 threshold + 12-frame greedy refractory | Official transition probability .1 Viterbi |
| Checkpoint selection | Historical selected 1k | Update 500 selected on same dev panel by declared F50 | Fixed decoder |
| Canonical beat F20/F50/F70 | .733/.778/.799 | .784/.830/.844 | .705/.804/.826 |

This is a useful comparison of complete systems using the same frozen feature source, split, and crop presentation budget. C_001 does not take the native scalar beat output as input. However, it is not a controlled decoder architecture experiment: feature-time layout, training objective, optimizer path, and inference interface differ. Equal update/exposure counts do not imply equal compute. It also does not isolate the value of a pretrained LLM because there is no corrected-layout LLM ablation or matched LLM-on-decoded-text pipeline.

Sources: C_001 report; F_full report; C_001 proposal; historical explicit-anchor report. The C_001 comparison is against one annotation reference and its recall advantage should be stated explicitly, with annotation ambiguity acknowledged.

## 3. Coordinate defect, extent, and proposed test

The adapter emits concatenated projected rows in stream order: 250 Transformer, then Grid, then Subgrid, alongside a concatenated coordinate vector. The historical prompt loop traversed all coordinates but started indexing the auxiliary latent tensor after the 250 frame latents. Thus auxiliary row j received frame_times[j] instead of its own Grid/Subgrid coordinate. The corrected default uses each auxiliary row’s actual crop-relative time.

Representative five-second case:

    Transformer coordinates: 0.00, 0.02, ..., 4.98 s (250 rows)
    Grid coordinates:        0.50, 1.50, 2.50, 3.50, 4.50 s (5 rows)
    Subgrid coordinates:     S event-selected 50-Hz times, S=8..18
    Adapter order:           [frame rows, Grid rows, Subgrid rows]
    Legacy placement:        Grid[j] and Subgrid[j] at frame_times[j]
    Corrected placement:     Grid[j] at Grid_time[j], Subgrid[j] at Subgrid_time[j]

So Grid is misplaced onto 0,.02,.04,.06,.08 s instead of .5,1.5,2.5,3.5,4.5 s. Subgrid rows are placed on the first S frame anchors rather than selected event times. Frame latents and timestamp tokens are unaffected. The vectors are not omitted or duplicated; their temporal association is altered. They may still influence the LLM as global contextual vectors, but the original timing is not faithfully represented.

Cache audit across 170 crops: 850 Grid vectors, all displaced >20 ms; 2,067 Subgrid vectors, 2,059 displaced >20 ms. Mean/median absolute displacement: Grid 2.46/2.46 s; Subgrid 2.3723/2.36 s. Max displacement: Grid 4.42 s; Subgrid 4.8 s. These are index-paired displacement measurements, not a causal estimate of performance impact.

The bug affects historical explicit-anchor V2 checkpoints trained with that builder, including BeatLLM-1k. A source audit also found the same full-coordinates plus NFR+j indexing pattern in train_explicit_anchor_joint_downbeat.py, so the joint-list checkpoint family is affected. The separate run_explicit_anchor_musical_pilot.py appears to have a distinct duplication/layout issue: it iterates full coords and stores auxiliary item indices j, then assembles those items from ad[j] while separately inserting ad[0:250] frame rows. The first 250 auxiliary entries may therefore duplicate frame latents at frame coordinates, with the tail indexing true auxiliary latents. Do not conflate this suspected pilot-specific issue with the full-training wrong-time-index defect; impact/checkpoint scope has not been mapped. F_full intentionally reproduced the legacy layout. C_001 is unaffected. A_002 used corrected coordinates; its shared 1k initialization was evaluated under a changed layout, so that continuation is not an exact historical-interface continuation.

No matched legacy-versus-corrected retraining exists. Proposed minimum test: paired continuations from the exact same historical 1k adapter checkpoint and optimizer state (or reset optimizer identically if unavailable), same fixed ordered crop/task schedule, prompt/target hashes, seed, batch and learning-rate schedule; only coordinate mode differs. Evaluate both layouts at update 0, then evaluate each arm under its own trained layout at predeclared milestones and endpoint. Primary analysis should include initial layout gap and paired difference-in-differences, plus endpoint difference, canonical integer-frame macro F50, and secondary P/R/F20/50/70, count/list accuracy, MAE, validity/EOS and parsed errors. No curve-triggered extension. Optional cross-layout inference is a distribution-shift diagnostic only. The estimand is the total effect of the coordinate-layout training/evaluation package for adapting a legacy-trained checkpoint, not the isolated effect of inference coordinates or a fresh-from-scratch corrected model.

**Critic review:** Critic C conditionally supported elements of the A_007 proposal: fixed artifacts/order, coordinate-only intervention, a paired integer-frame F50 endpoint, recording bootstrap, and no curve-triggered extension. Critic C did not inspect final machine configs or this consolidated report, so this is not blanket execution approval. Critic A independently recommends both-layout update-zero evaluation, same optimizer moments or identical reset, initial-gap-adjusted difference-in-differences, and optional 2x2 cross-evaluation. A_007 specifies 500 updates per arm, 0/250/500 milestones, about 2 GPU-hours combined, and a 48-GiB planning envelope plus an 8-GiB reserve. A_002 measured 0.814 GPU-hours for two 500-update arms and about 40.5 GiB peak. The smaller A_007 pilot scopes any null to 500 updates; it does not rule out longer adaptation effects. Final config review, artifact hashes, and safe resource gate remain required.

## 4. Evidence matrix: what is demonstrated

Results below belong to incompatible checkpoints, protocols, and panels. They must not be merged into one model description.

| Capability | Best evidence | Input, supervision, controls | Limits / strength |
|---|---|---|---|
| Frozen LLM numerical retrieval | Exact copy of supplied decimal-second and integer-centisecond sequences at 5/10/20 s. Separate explicit time-anchor control: first beat 16/16 within 20 ms; recoverable full-list F=1 through 10 s, .991 at 30 s | Textual grids explicitly contain answers; no audio inference | Text-copy feasibility, not audio understanding; long lists cap and exact interval retrieval degrades |
| Continuous representation access | DeSTA V1 10k: correct context 62.1% vs constant 49.4%, +12.7 pp [9.5,16.0]. Meter balanced-swap donor score 74.4% | Frozen Explore This continuous streams and natural-language questions; analytic/verified targets; constant/no-context and donor controls | V1 derived channels defective, class imbalance, one development fold. V2 corrected feature derivation but overall +3.38 pp [.52,6.23] correct-vs-constant and weaker overall. Moderate exploratory evidence |
| Dependence on supplied musical input | DeSTA V1 donor swaps follow meter/regularity. V2 10k selected balanced meter swaps: 73.1% donor target, 14.1% original retention, 75.6% answer flips. Joint semantic C donor target F50 .769 beat/.538 downbeat vs original .246/.064 | Same question, donor features, changed ground truth; other task controls | Selected pairs and shifted feature distributions. Supports input dependence, not causal mechanism or broad generalization |
| Beat timestamp generation | BeatLLM-1k canonical F20/F50/F70 .733/.778/.799; separate joint-list update750 beat F50 .740; CNN is not an LLM and reaches .784/.830/.844 | Audio-derived continuous features; beat timestamp targets; text output | BeatLLM exact list only 1/170; list coherence low. Event retrieval is demonstrated, high-precision complete sequence generation is not |
| Downbeat timestamp generation | Joint-list update750: downbeat-only F50 .570, joint downbeat .420. Separate semantic C update500: downbeat-only .645, joint .491 | Continuous features, explicit beat/downbeat/joint supervision | Different checkpoints. Separate vs joint downbeat exact sequence agreement 8.2%. Same-crop native Viterbi downbeat F50 .688 |
| Local tempo | DeSTA V1 10k numerical ±2 BPM 25.3%; V2 10k 35.1%. Retrospective coarse category accuracy V1 87.7%, V2 85.7% | Continuous features and explicit tempo question; constant-context control | Retrospective coarse binning was not separately trained categorical QA. V1 upstream regional estimates within ±2 only 55.2%; trend remains weak |
| Beats per bar / meter | DeSTA V1 10k pooled/macro 90.3/79.6%; V2 89.6/82.2%; balanced selected-swap donor accuracy 74.4/73.1% | Actual continuous features and meter instruction; constant and donor controls | Four-beat prevalence inflates pooled accuracy. Joint-list stable beats/bar exact accuracy 33.3%; semantic C 45.8% on separate stable subset, with extra bars |
| Rhythmic region comparison | DeSTA V1/V2 79.9% pooled | Continuous features; comparison instruction supervised | Always answered “similar”; 123/154 similar correct, 0/31 dissimilar. No demonstrated relational comparison |
| Alternative meter interpretations | D_001 textual phase counterfactual: matched BF16 Qwen-27B 89.5% over 200 answers, both pair members right on 79/100; Qwen-9B BF16 50%, always “no” | Explicit beat and counterfactual downbeat boundaries in text; balanced 100 pairs | Narrow text reasoning, one relation/form, different checkpoint revision/training history. No quantization confound in D_001. Not audio-conditioned musical meter interpretation |
| General rhythmic reasoning | D_001 Qwen-27B same-bar supplied-boundary score above; earlier 12-pair interval and polarity controls used different checkpoints/configurations | Explicit operands and changed boundaries in text | Qwen-9B did not follow phases in D_001. No evidence of broad compositional reasoning from continuous representations |
| Instruction following on one representation | Synthetic Stage1 instruction-diverse 30k: validation macro direct/balanced 52.69/52.12%; dev 51.85/51.29%; reconstruction-only validation 16.94/18.67%. DeSTA answers several families from shared continuous streams | Synthetic numerical representation for Stage1; real audio-derived representation for DeSTA | Different models/tasks. Middling direct accuracy, task collapse and format errors limit claims |
| Held-out question wording | DeSTA V2 10k on held-out t3 templates: canonical exact 48.7%, normalized exact 35.8%, EOS 99.7% | Audio-derived features; held-out template family | Semantic accuracy 51.8% pooled /37.0% macro, one held-out formulation family is not broad paraphrase generalization |
| Exploit info absent from native decoder | BeatLLM 1k had 124 annotation-matched events absent from native threshold output; only 16/124 had Subgrid pBeat>.5 within 50 ms. A004 unique matched events: BeatLLM 42, CNN 52, Viterbi 11 | Same representation; native/CNN comparisons; cached scalar and posterior support | Does not test all Transformer/Grid evidence or low-posterior candidates. A003's strict one-frame intersection retained 83% of BeatLLM events and gave no useful F50 gain (intersection-minus-BeatLLM -.0138, 95% CI [-.0306,+.0022]). It is a precision filter on BeatLLM outputs, not a candidate-support test and does not repair CNN-only misses. Evidence of output complementarity, not proof of LLM-unique information |

**Strongest single broad multitask checkpoint:** DeSTA V1 10k, since it answers multiple actual-audio-derived QA families from continuous inputs with context and donor controls. It is not the BeatLLM timestamp checkpoint, has a derived-feature defect, and comparison collapses. For beat/downbeat list generation, the separate joint-list update750 is the relevant checkpoint, with weak joint coherence.

Sources include current D_001 artifacts: configs/experiments/D_001_phase_panel.json and research/results/D001_20261201.md. Sources include historical reports: reports/research_ledger.md; reports/explore_this_desta_diagnostic_report.md; reports/explore_this_desta_v2_report.md; reports/explore_this_post_v2_bottleneck_investigation.md; reports/explore_this_joint_downbeat_report.md; reports/explore_this_rhythmic_probability_semantic_accessibility_v1.md; reports/stage2a_focused_feasibility.md; reports/explicit_time_anchor_text_grid_report.md; reports/cross_llm_rhythm_v1/cross_llm_rhythmic_reasoning_report.md.

## 5. What C_001 challenges and what it does not

C_001 directly challenges whether an LLM is needed for competitive beat detection. It is relevant to claims that BeatLLM beats a specialist decoder or an added conventional decoder. It does not test whether a frozen LLM can access continuous features for other tasks, nor whether it adds instruction-conditioned interpretation.

C_001 tests beat tracking only. It has no downbeat objective, tempo or meter target, bars-per-measure output, alternative pulse level, joint beat/downbeat structure, variable meter, multi-region relation, or longer context. Its crop is five seconds.

A strong comparator should render CNN/native detections, classes, and uncertainty as structured text and ask the same frozen LLM the same questions. Existing hard-text controls show frozen Qwen copies threshold event lists exactly 100% beat / 98.2% downbeat relative to supplied events; explicit timestamp-grid controls show precise text copying. This pipeline could reproduce event lookup, local interval arithmetic, and possibly coarse tempo or meter derivation when evidence is supplied. Yet Qwen's exact native bar-count list reproduction was only 7.0% and exact human bar list 4.9% in one control; phase reasoning is highly model/checkpoint dependent. Direct continuous access could help by retaining uncertainty and dense latent evidence discarded by decoding. That advantage has not been isolated against the structured-text pipeline.

## 6. Beat gap and GuitarSet

A004 uses one-to-one target matching at ±2 frames:

| System | Target events matched | Unmatched predictions | Missed targets | Macro F50 |
|---|---:|---:|---:|---:|
| BeatLLM-1k archived | 1,416 | 411 | 317 | .7784 |
| C_001 CNN update500 | 1,529 | 353 | 204 | .8296 |
| Explore This Viterbi | 1,425 | 279 | 308 | .8045 |

There are 1,733 targets. All three detect 1,279; BeatLLM-only/CNN-only/Viterbi-only detections are 42/52/11. CNN misses fewer and has fewer false positives than BeatLLM; Viterbi has the fewest unmatched outputs. A006 found no near-target duplicate errors. Among bracketed unmatched predictions, midpoint-phase counts were BeatLLM 163/347, CNN 143/273, Viterbi 92/215; these similar profiles do not establish a BeatLLM-specific subdivision mechanism. Crop/outside/unbracketed counts were 64/80/64. These data do not isolate phase, meter, crop boundary, or generation as the main cause.

GuitarSet F50 is BeatLLM .618, CNN .784, Viterbi .712 (n=23). BeatLLM also trails native local-max there (.743), while it exceeds native local-max on ASAP (.655 vs .613). A002 increased GuitarSet exposure to about 52% in a 500-update continuation: GuitarSet F50 .5981 equal-corpus vs .6071 weighted, delta +.0090, paired CI [-.0589,+.0873]; all-panel delta -.0003 [-.0203,+.0212]. This failed the predeclared +.03 follow-up threshold. It does not isolate historical layout effects. The A006 extra-event phase profile is similar across systems and does not explain the corpus-specific gap.

Established findings: the auxiliary misalignment is real; the development subset is small; extra beat timing differs by model; extra exposure did not show a meaningful gain in this test. Acoustic/annotation causes, excess subdivision as the cause, and whether corrected alignment rescues GuitarSet are hypotheses only.

## 7. Evaluation conventions

Canonical 50-Hz integer-frame matching uses 1/2/3-frame tolerances for F20/F50/F70. One frame is 20 ms. Historical decimal-second scoring compared floating values directly to .02; values mathematically one frame apart sometimes became .020000000000000018 and failed. Of 1,327 candidate pairs within one integer frame, 468 decimal differences exceeded 20 ms; the integer matcher gained 467 matches.

| Canonical integer-frame result | F20 | F50 | F70 |
|---|---:|---:|---:|
| BeatLLM-1k | .733 | .778 | .799 |
| C_001 update500 | .784 | .830 | .844 |
| Official Explore This threshold beat | .696 | .797 | .819 |
| Official Explore This Viterbi beat | .705 | .804 | .826 |

For context, the separate fixed native activation-peak diagnostic at threshold `.35` and 12-frame refractory gap scores `.712/.815/.838`; it is not the official structured decoder. C_001 is +.0146 F50 against this stronger activation setting, but the paired 95% interval `[-.0028,+.0328]` includes zero. BeatLLM F50 `.778` is below this `.35` result. Keep the fixed `.35` diagnostic distinct from both native local-max `>.5` and official Viterbi.

Historical decimal F20 is BeatLLM .475898 vs native local-max .389677; these are legacy scores and not comparable to canonical integer F20. Corrected integer-frame BeatLLM-minus-native local-max F20 is +.036643, paired record bootstrap 95% CI [-.002464,+.075467], so the tight-tolerance advantage is uncertain. BeatLLM is below Viterbi at F50/F70; BeatLLM−Viterbi F50 is -.0261 [-.0594,+.0063]. C_001 is higher than BeatLLM at all three point estimates; its paired F50 advantage is +.0513 [.0209,.0835]. CNN−Viterbi F50 is +.0251 [.0054,.0464]. Intervals are development-only, and C checkpoint selection used this panel.

The integer-frame F20 of `.732859` is the **archived** BeatLLM prediction file rescored under the canonical frame metric. F_full's **current replay** scores `.731595` and differs from the archived strings on 33/170 crops. The floating-point tolerance correction explains historical decimal `.475898` to archived integer-frame `.732859`; it does not explain the separate archive-to-replay difference. Preserve these as distinct prediction artifacts with unresolved provenance. Their F50/F70 are close. Do not combine historical decimal and integer-frame scores.

A common continuous-time mir_eval 0.8.2 recomputation of archived BeatLLM, C_001, and official outputs was not completed: the dependency was unavailable and a wheel fetch stalled. No substitute was called mir_eval. Thus this review reports canonical integer-frame outputs and preserves legacy decimal values separately. The saved predictions allow a later CPU-only harmonization.

Sources: research/results/F20_metric_reconciliation.md; research/results/official_explore_this_decoder_reconciliation.md; research/results/C001_20261201.md; research/results/A004_20261201.md.

## 8. Reproducibility

F_full uses the same current local Qwen snapshot, checkpoint, feature caches, prompts, BF16, greedy settings, EOS, and 256-token cap in the preserved historical source and new library. All 10 stage checks passed over 170 crops: max raw-feature/time, adapter/coordinate, interleaved embedding, question embedding, and teacher-forced-logit deltas were zero; generated token IDs matched 170/170; validity and EOS were 170/170. This is valid current-environment code migration parity.

The archived response strings match current legacy replay on only 137/170 rows; 33 differ (ASAP 12/56, Ballroom 16/86, Candombe 1/5, GuitarSet 4/23). A CPU comparison joined archived predictions and F_full replay by recording, crop start, and target frames; `difflib.SequenceMatcher` ratio mean/median was .9821/1.0. Parsed event counts differ on 6/170 rows. F_002 found all archive outputs explicitly report EOS and no truncation; all replay rows contain EOS and have at most 155 generated token IDs including EOS, below the 256-token cap, so zero replay cap hits are inferred (the replay artifact has no explicit truncation field). Of mismatches, 27 retained event count but changed positions, four replayed with more events, and two with fewer. Maximum-cardinality matching across the mismatched-row event lists yields 290/341/355/357 matched event pairs within 0/1/2/3 frames; the residual unmatched counts (archive plus replay events combined) are 189/87/59/55. This is mostly high-overlap drift but includes larger sequence differences; it narrows the phenotype without identifying the cause. Original inference logs lack original Qwen weight-file hashes and complete runtime package versions. Current files are now hashed, but historical identity and remote-revision equivalence are not verified. Tokenizer/config, generation settings, attention implementation, numerical precision, package/CUDA versions, hardware, and nondeterminism remain candidate gaps, not established causes. The F_002 stopping rule recommends no further diagnostic inference or environment reconstruction absent new provenance artifacts.

Future provenance should hash model weights, tokenizer and model/generation configs; record package lock, CUDA/driver/hardware, attention kernel/dtype, prompt/token IDs, seeds/determinism, feature/cache/manifests/targets, checkpoint/optimizer/sampler/RNG, full generated IDs including EOS, parser and scorer version. Keep archived, replay, and corrected-layout outputs distinct.

## 9. Ranked experiments

Estimates are planning ranges, not resource guarantees. Use the established GPU safety gate; no run should begin while devices are not safely available.

1. **A_007 matched coordinate-layout continuation.** Question: does correcting the actual temporal association improve BeatLLM? Critic-reviewed design above; 500 updates per arm, same historical 1k checkpoint and optimizer moments (or same reset), schedule/examples, both layouts at update zero, paired difference-in-differences and own-layout endpoints. Estimate about 2 GPU-hours combined; A_002's measured 0.814 GPU-hours for two 500-update arms and 40.5 GiB peak is a planning reference, not a safety guarantee. This resolves an important confound. A null at 500 updates is budget-scoped. High ICME value.

2. **Structured-text pipeline against direct continuous input.** Question: does direct soft representation add anything over CNN/native event detections and uncertainty rendered to text? Same examples, questions, targets and held-out recording split; include text-copy, constant-context and donor controls. First implement and score CPU-side text construction; inference estimate 1–3 GPU-hours for 200–500 Qwen-9B prompts, approximately 30–50 GiB VRAM depending on batching. This is the most direct test of the conceptual contribution. High ICME value.

3. **Balanced instruction-conditioned interpretation on corrected features.** Test tempo, meter, comparison, event retrieval and ambiguity in one representation with balanced answers, held-out wording, donor swaps, no-context and class-macro scoring. Start with 1,000–2,000 presentations and a fixed go/no-go budget; estimate 4–8 GPU-hours plus evaluation. Expand only if correct context beats constant and donor targets are followed. High ICME value if successful.

4. **Feature ablations / initialization.** T_001 allocates 1,000 further updates per arm, but its so-called DeSTA initialization is the selected BeatLLM update-1000 warm start, already exposed to 1,000 beat-list updates; it is not the original DeSTA V2 initialization. B_002 is a revised original-DeSTA-versus-random initialization proposal and has conditional design support, but execution is blocked pending the coordinate-layout result and trainer/schedule fixes. Critic A verified the original DeSTA V2 checkpoint SHA, exact 53-key/shape compatibility and 3,139,066 parameters; its metadata says 10,000 presentations / 2,500 optimizer updates and no explicit-anchor interface. The current checkpoint_step() checks cumulative_updates/step/updates/presentations but not optimizer_updates, so loading it could be misread as step 10,000. Require model-only initialization with step reset to zero or corrected counter precedence, and reset optimizer/scheduler. B_002 configs currently set fixed_schedule=false, so materialize and hash one shared 1,000-row order or verify exact row IDs from deterministic sampling. Reserve a 48-GiB estimate plus 8-GiB margin. Do not describe this as approved to execute until those blockers and final config review are cleared.

5. **Joint beat/downbeat objective and variable meter.** Existing joint-list coherence is weak. If instruction and structured-text studies justify direct generation, use balanced beat/downbeat targets and held-out variable-meter examples, score event F, bar coherence, and cross-question agreement. 2–3 matched 1k runs, around 8–12 GPU-hours. Medium-high paper value, conditional.

6. **C_002 soft-posterior text interface, then further reasoning only if justified.** C_002 compares text serialization of valid Subgrid posterior rows with continuous semantic arm C, hard event-list text, question-only prompts and a deterministic decoder. Critic A conditionally approved the corrected design; it requires mandatory donor grounding, frozen prompt/decoder manifests and paired-bootstrap noninferiority analysis. It remains gated on exact joins, posterior checks, prompt and donor hashes, preflight memory, and a fresh safe GPU resource gate. This is a practical interface comparison, not a pure modality ablation, because continuous C uses a trained adapter and more feature streams. D_001 already provides a matched-BF16, 9B/27B explicit-text phase comparison; its narrow scope and different checkpoint histories remain limitations, not a quantization confound.

**E_002 external benchmark gate:** conditional support is for metadata-only eligibility and provenance checks, with zero GPU, no data download, no labels/predictions, and no sealed split metadata. It does not authorize an external model run. GTZAN remains excluded; only consider a future comparison if recording/composition disjointness, permissions, and test-split authorization are established from authoritative sources. Otherwise retain the no-run decision.

Do not repeat A002 exposure weighting, the completed small semantic C/B/A study, or fusion/intersection analyses without a new question. The fixed .35 scalar-activation score and previous Qwen filter do not justify generic postprocessing work.

**Independent Critic review of prioritization:** Critic A favors a bounded layout test over reweighting/fusion: A002 was null, A003 fusion negative, A004 shows different but limited error sets, and A006 midpoint profiles are similar. It recommends identical 1k initialization, optimizer state/reset, crop order and task schedule; evaluate both coordinate layouts at update zero; predeclare fixed budget and no extension; use canonical metrics and paired recording uncertainty; treat the result as exploratory adaptation evidence, not generalization or a pure inference contrast. The separate conditional Critic C feedback applies only to specified A_007 proposal elements, not the final configs or this report. No blanket execution approval is implied.

**Focused Critic signoff:** Critic A reviewed the final report framing and priorities and approved them without blocking scientific corrections. This was not an independent recomputation of the raw metrics; the separate Results/Evidence review verified the principal tables and archive/replay audit.

## 10. Claim readiness

| Claim | Status | Required next evidence |
|---|---|---|
| Frozen Qwen copies explicit timestamp text and performs narrow textual arithmetic | Supported narrowly | More relations/wordings for broad reasoning |
| Frozen Qwen accesses audio-derived continuous representations | Preliminary support from correct-vs-constant and donor controls | Correct-layout comparison and held-out recordings |
| BeatLLM is competitive for beats | Mixed; below C_001 on this panel | Independent evaluation, corrected alignment, fixed checkpoint protocol |
| BeatLLM exceeds native structured decoding | Not established | Independent test and common scorer |
| BeatLLM produces coherent joint beat/downbeat/meter structure | Weak | Better cross-question agreement and held-out variable meter |
| BeatLLM accesses information absent from native decoder | Open | Compare full feature-score evidence, not only high-threshold candidates |
| BeatLLM adds instruction-conditioned understanding beyond a conventional pipeline | Open and central | Direct continuous vs strong structured-text Qwen comparison |
| Timestamp interleaving is novel | Do not claim | Related temporal grounding exists; claim the specific system combination only after literature audit |

## Direct answers

**How concerned should we be about the CNN result?** Significantly concerned for beat-tracking claims. It is a serious same-feature baseline that exceeds BeatLLM at every canonical tolerance on the reused dev panel. Selection bias and the alignment confound limit generalization.

**Does it undermine the original contribution?** It undermines claims that the LLM is necessary or superior for beat event detection. It does not by itself refute frozen-LLM continuous musical accessibility, but that contribution must beat a strong conventional-decoder-plus-LLM baseline on controlled tasks.

**How promising is coordinate correction?** High priority as a validity fix; effect size is unknown. A002’s corrected-layout continuation did not improve beat F50 from its corrected-layout initialization, so correction is not an automatic performance fix.

**Most important unresolved question:** after temporal alignment is controlled, does direct continuous access give the frozen LLM robust, counterfactually grounded instruction-conditioned abilities beyond a conventional decoder that supplies structured text?

**Three highest-value experiments:** (1) matched legacy/corrected layout continuation; (2) structured-text pipeline versus direct continuous-feature model on identical QA tasks; (3) balanced instruction-conditioned interpretation on corrected features with held-out wording and recording controls.

## Sources and open items

BeatLLM repository sources: research/results/C001_20261201.md; research/proposals/C_001.yaml; research/reviews/C_001.md; research/results/A004_20261201.md; research/results/A006_20261201.md; research/results/F_full_20261201.md and raw JSON; research/reviews/F_full_20261201.json; research/proposals/F_002_archived_replay_drift.yaml; beatllm/representations/temporal.py; beatllm/adapters/multistream.py; beatllm/conventional.py; docs/checkpoint_compatibility.md; research/results/F20_metric_reconciliation.md; research/results/official_explore_this_decoder_reconciliation.md; research/results/native_recovery_baselines.md; research/results/A002_20261201.md; research/results/A003_20261201.md; research/proposals/A_007_coordinate_layout_continuation.yaml; research/proposals/C_002_soft_posterior_text_interface.yaml; research/proposals/T_001.yaml; research/proposals/B_002_desta_initialization_revision.yaml; research/proposals/E_002_external_benchmark_no_run.yaml.

Historical workspace sources: reports/research_ledger.md; reports/explore_this_desta_diagnostic_report.md; reports/explore_this_desta_v2_report.md; reports/explore_this_post_v2_bottleneck_investigation.md; reports/explore_this_joint_downbeat_report.md; reports/explore_this_rhythmic_probability_semantic_accessibility_v1.md; reports/stage2a_focused_feasibility.md; reports/explicit_time_anchor_text_grid_report.md; reports/cross_llm_rhythm_v1/cross_llm_rhythmic_reasoning_report.md.

Open items: complete common continuous-time scoring if mir_eval becomes available; verify which descendant checkpoint families used the defective builder from per-checkpoint provenance; freeze and execute the critic-reviewed layout protocol only after safe resource gate; preserve sealed data until the protocol and checkpoint selection are frozen.

