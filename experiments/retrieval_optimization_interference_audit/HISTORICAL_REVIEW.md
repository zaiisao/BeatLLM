# Historical evidence and non-duplication

Reviewed the publication-cleanup comprehensive report and historical review, main model provenance and experimental history, and the reports on the timestamp-relational, question-conditioned retrieval, timestamp-latent infusion, matched-evidence, representation-comprehension, constrained-event selection, atomic reasoning, and structured-intermediate branches. The checkpoint inventory records the exact local artifacts used here.

| Evidence | Implication for this audit |
|---|---|
| B1's 2,000-update relational mixture had a nonmonotonic trajectory. Its full-panel equal-task F50 was .650 at zero, .695 at 250, .673 at 500 and .715 at 2,000. Intermediate 100-row values are not directly comparable. | Evaluate matched checkpoints rather than assume monotonic deterioration. |
| C0/C1/C2 and evidence-first studies in the comprehensive report and provenance document distinguish direct QA, generated evidence and supplied evidence. Evidence-first retrieval was weak. | Test intermediate generation and oracle/altered prefixes with the same continuous input. |
| Event preference E0–E3 gave mixed event changes and no convincing overall advantage. M2 genuine masked diffusion reduced joint beat/downbeat F50 by .070/.081 versus M0. | No preference, diffusion or new auxiliary objective is trained here. |
| Ordinary S1 CE continuation improved some joint metrics, with mixed tempo/bar results. O2-250 continuation controls preserve the same architecture. | Distinguish training loss from free generation and examine individual checkpoints. |
| Native decimal anchors improve temporal grounding. Timestamp-relational experiments preserved numerical behavior more readily than musical information when separate musical tokens were removed. | Preserve native anchors and separate musical embeddings. |
| Question-conditioned retrieval achieved .470 versus .470 matched question-independent and .490 ordinary continuation on long relational QA. Donor/zero-audio controls showed use of music, while wrong/null retrieval questions rarely changed outputs. | Do not repeat cross-attention training. |
| Matched evidence gave .612 deterministic O2 retrieval versus .453 direct continuous QA. Local continuous evidence helped only when the target was in-window. Perfect textual evidence reached about .557 permissively and contained truncated outputs. | Preserve continuous inputs and distinguish retrieval, reasoning and format. |
| Representation-comprehension found a +.50 s shift moved beat predictions toward shifted targets. Transformer dominates, Subgrid contributes and Grid was weak. Mid-Qwen beat information was linearly recoverable. | Repeat the historical frame-aligned probe methodology with matched checkpoints and controls. |
| Constrained selection removed truncation but did not reach the deterministic oracle. Atomic comparisons isolated temporal filtering as harder than event-type filtering. Structured textual R1 improved .6217 to .7100. | Textual reasoning gains alone do not establish musical retrieval. |
| Structured intermediate A/B/C continuation gave .520/.463/.525 relational accuracy respectively, compared with O2 .453, while standalone tracking fell. | Inspect intermediate targets and free generation alongside teacher-forced losses. |

Sources are the reports named in the request. Historical branch tips and local checkpoint hashes are recorded in the inventory. No historical candidate is retrained and no new architecture or auxiliary loss is introduced.
