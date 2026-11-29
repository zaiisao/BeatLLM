# Reproducibility

## Versioned inputs

* Explore This upstream: pinned submodule `066c36ea8c82661b77938ee88e3e0a10070ce494`.
* Beat This annotations: pinned submodule `fd9fcc0896cb78730bae735102c8753ef3a3badd`.
* Qwen3.5-9B: Hugging Face revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` where that revision is available; use the exact local model snapshot otherwise and record its snapshot hash.
* Historical environment evidence: Python 3.12.3, PyTorch 2.11.0+cu128, Transformers 5.24.1, NumPy 2.5.4, PyYAML 6.0.2, safetensors 0.8.0, Accelerate 1.16.0, tokenizers 0.23.3.

These are historical compatibility pins, not a promise that every package index currently hosts the same CUDA wheel. Install the appropriate PyTorch CUDA wheel for the host, then install the Qwen optional dependencies.

## Manifests and crops

Record-level split identity must be disjoint. Feature extraction uses exactly the manifest crop at `start_frame` and `crop_duration_s`, rather than extracting a full recording and slicing bidirectional states. Every derived manifest should retain corpus, recording ID, fold, crop offset, target provenance, source feature hash, and cache schema. Keep confirmation and test manifests out of train/evaluation configuration entirely.

## Training

All run settings live in YAML. A checkpoint includes adapter/projection state, optimizer, scheduler, sampler state, update count, configuration, and available RNG states. `resume_mode: exact` checks schedule- and model-defining fields; `fresh_schedule` is explicit and does not pretend that a new schedule is an exact continuation. Validation selection and generation length are config-defined. Use fixed seeds but also record framework/hardware versions and actual corpus/task/crop exposure.

## Evaluation

Store raw generated strings and token IDs at record level, then store parsed and aggregated metrics separately. The canonical evaluator reports event matching at integer-frame tolerances for 20/50/70 ms, strict validity, exact list/count, timing error, per-corpus results and optional paired recording bootstrap. Donor controls must use same-duration, coordinate-matched features and compare predictions to both original and donor targets. A changed answer alone does not demonstrate grounding.

Historical reports use more than one parser, native decoder, crop panel, or metric convention. They are not directly comparable unless the exact panel and evaluator match; these distinctions remain part of each experiment record.
