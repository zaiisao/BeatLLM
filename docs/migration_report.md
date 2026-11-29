# BeatLLM migration report

## Result

A new local Git repository was created at `/data/ssd0/jaehoon/codex-home/Documents/Codex/BeatLLM`. The core implementation, shared data/task/training/evaluation utilities, command-line scripts, tests, historical registry and reproduction documentation are present. No remote was configured and no existing experiment workspace was edited.

## Repository and commits

The repository is intentionally separate from the experiment checkout. Current local history:

1. `a7d06fd docs: record migration audit and experiment registry`
2. `79e28f1 build: pin upstream Explore This and Beat This annotations`
3. `39440e5 feat: implement reusable BeatLLM core`
4. `889f38f docs: add migration findings and reproduction recipes`

Implementation and final documentation commits are being completed after the verification pass. Submodules use the official URLs `https://github.com/CPJKU/explore_this.git` and `https://github.com/CPJKU/beat_this_annotations.git`, pinned respectively to `066c36ea8c82661b77938ee88e3e0a10070ce494` and `fd9fcc0896cb78730bae735102c8753ef3a3badd`.

## Code size and organization

The audited old workspace has 143 Python files and 18,620 lines under `src/` and `scripts/` (excluding upstream submodules and generated data). The new implementation contains 32 library Python files / 2,289 lines, six script Python files / 610 lines, and six test files / 412 lines. Within the library, training/checkpoint code is 159 lines and evaluation is 505 lines. The core is compact relative to the exploratory workspace. It consolidates repeated adapters, prompt/target serialization, loading, optimizer loops, checkpoint handling, parsing and controls into shared modules. The registry retains source/report pointers for historical work rather than copying old scripts wholesale.

## Equivalence and tests

The historical and new multistream adapter implementations were loaded on CPU and evaluated with identical synthetic feature tensors. Parameter counts were 3,139,066 each; state-dict key order matched; output maximum absolute difference was exactly 0.0; temporal coordinates and validity masks matched. This establishes adapter-level equivalence for that fixture only.

`PYTHONPATH=. /home/jaehoon/physmard_work/venv/bin/python -m pytest -q`: **20 passed**. Tests cover parameter shapes/count, frozen-backbone behavior, adapter gradients, annotation leakage rejection, crop-local coordinates, anchor ordering and timestamps, quantization boundaries, split isolation, annotation parsing, deterministic sampler restoration, old/new cache schemas, donor-coordinate preservation, strict/recoverable parsing and summaries, integer matching, and checkpoint restoration. CPU compile checks are also part of the final verification.

Historical artifacts were subsequently recovered from the original training environment and configured storage paths; see `artifact_recovery.md` and `manifests/historical_artifacts.json`. Three principal checkpoint hashes were verified against report values. Saved full-data predictions replay through the new evaluator with matching aggregate metrics. A GPU script for old/new embedding, logits, generation and parsed-metric regression is ready but was not run because all four GPUs were saturated. No end-to-end equivalence is claimed.

## Environment and GPU verification

The inspected historical software stack was Python 3.12.3, PyTorch 2.11.0+cu128, Transformers 5.24.1, NumPy 2.5.4, PyYAML 6.0.2, safetensors 0.8.0, Accelerate 1.16.0 and tokenizers 0.23.3. Qwen revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` is recorded in configs.

The host has four GPUs (one RTX A6000 and three RTX PRO 6000 Blackwell cards); CUDA-enabled PyTorch 2.11.0+cu128 reports all four devices. At the latest check all devices were at 99–100% utilization, with about 5–8 GB free. Existing GPU jobs were left untouched. The regression was not attempted because it would contend for resources with active jobs.

## Preservation and limits

No training was run. No confirmation, GTZAN, or test records were evaluated. Audio, caches, weights, checkpoints, and predictions were not copied into the new repository. Existing source workspaces were treated as read-only; this migration wrote only under the new BeatLLM directory. No remote publication occurred.

Remaining limits: old checkpoint files and model snapshots are not locally available for direct loading; GPU-dependent integration checks remain; historical crop panels and metric/parser conventions are not uniformly interchangeable; the package supplies manifest-based data plumbing rather than downloading/rebuilding private audio datasets. Before research resumes, mount/hash the exact weights, run the bounded end-to-end regression on an approved free GPU, and review the upstream/old source diff for checkpoint-specific hooks.
