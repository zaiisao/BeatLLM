# Historical evidence and lineage

The historical results are context, not fresh matched backbone measurements.

- rhythm_report: `research/overnight-rhythm-evidence-20261223-053250` at `cfff8a3743d48212a21db3109a7aea5e465e30bb`, `experiments/overnight_rhythm_evidence/REPORT.md`, SHA-256 `9e6d2d506917e7be8123852b159eddafc5724e8a7dee4d74be0898817636e8cd`.
- rhythm_tables: `research/overnight-rhythm-evidence-20261223-053250` at `cfff8a3743d48212a21db3109a7aea5e465e30bb`, `experiments/overnight_rhythm_evidence/TABLES.md`, SHA-256 `1963cf1c044a6eb9d31599393b9bca417b9ed6a78fea063b65d36aec8025b10d`.
- causal_report: `research/context-length-causal-audit` at `cd7e02e7ddead6514cb82d01ce4a9fd6b00de0d9`, `experiments/context_length_causal_audit/REPORT.md`, SHA-256 `7e7f8edfc6868dae3f40004bc8db8ff89afff4121b4a4180ae9a0ab42a722e27`.
- causal_conclusions: `research/context-length-causal-audit` at `cd7e02e7ddead6514cb82d01ce4a9fd6b00de0d9`, `experiments/context_length_causal_audit/CAUSAL_CONCLUSIONS.md`, SHA-256 `d85d811cbb7672196e14cc785ee91f2aa9a39812a2edc04afb09aef8f0ddee11`.

The historical 59-recording 30 s O2 full path scored 63.96/57.34 beat/downbeat F50; full encoding with local adaptation and generation scored 72.04/68.71. Full adaptation with local generation scored 71.50/67.23. These are recording macro development results. The context audit found that visible context, question scope and output history interact; it did not establish a pure physical length effect. Its small fixed passage interventions cannot be added to explain the stitched gain.

Canonical O2-250 SHA-256: `36691be227b12124c60fefeb5540b2ab1abe30c06cd650c63712c7355900d35d`. Its saved lineage and historical predictions are separate from the fresh matched reference. The historical S1 path used 6,000 updates before O2 continuation; the fresh study uses 3,000 matched local examples and therefore cannot establish convergence or compare training efficiency directly with O2. The historical training lineage is documented in `docs/TRAINING_LINEAGE_20261205.md` and `docs/PUBLICATION_HANDOVER_20261206.md`.

The native Viterbi and C001 results in the rhythm report are external comparators, not inputs or learned components in the backbone study. No evidence from the historical context audit establishes that scaling the LLM resolves the observed deficit.

The older `artifacts/long_context_official/predictions_{5,10,20,30}s.jsonl` were checked against their accompanying `repro/run_long_context.py` and `repro/score_long_context.py`: they use S1-6000, not O2-250. They are not reused as O2 predictions.
