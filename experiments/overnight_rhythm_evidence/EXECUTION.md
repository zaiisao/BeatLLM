# Execution and failures ledger

Started 2026-12-23 05:32:22 KST. Hard deadline 11:32:22 KST, with the last 30 minutes reserved for verification and publication. Substantive work finished early. See STATUS.json for final coverage and protocol.json for the frozen comparisons.

## Execution

- Verified the requested origin and base, and isolated the study in a separate clone. Existing checkouts were left alone.
- Checked host GPU visibility with nvidia-smi and CUDA in the project Qwen environment. Used GPU 0 (RTX A6000) for frozen inference, with offline model access. CPU ridge probes used training-only features and were disposable.
- Verified the O2 and Explore This checkpoint hashes and the local Qwen revision. The historical C001 checkpoint and its available provenance were checked separately. The original C001 training schedule was not available, so its stated fold split cannot be independently reconstructed.
- Froze the protocol and matched IDs before the new comparisons. Replayed the historical inference settings, including a 944-row local replay. Raw generations and token sequences matched the historical local rows. Other fresh comparisons use their own paired controls.
- Completed timing controls, matched A/B/C/D context paths, standalone comparisons, feature/state audits, probe readouts, bounded QA edits, atomic choices, instruction controls and cost measurements. The raw predictions were written before scoring.
- Re-ran the CPU scoring in a clean process. Verification checks coverage, uniqueness, split exclusions, pairing and source identities. The verification JSON records the checks.

## Recoveries and exclusions

- The first fresh local runner failed on a missing parser import. Added the import and reran the missing arm. The completed replay passed parity.
- An initial context/state audit compared the wrong tensor fields and then used a mismatched mask. Corrected the audit indexing and reran it. No model or source features were changed.
- The cost runner required the same parser import correction. Completed the fixed bounded measurements afterward.
- The first dense C001 comparison used an unmasked candidate set. The original output remains in local_dense.jsonl. The primary result uses valid Subgrid support in local_dense_v2.jsonl.
- A preliminary sparse-peak donor plan had invalid matching criteria. It is retained as qa_plan_invalid_sparse_peaks.json and excluded from primary inference. Corrected plans and the exploratory synthetic fallback are labeled separately.
- No confirmation, independent test or GTZAN data were used. No persistent model updates, new training, checkpoint changes or production promotions occurred. No unrun result is presented as a measurement.
