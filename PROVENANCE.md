# Reference implementation provenance

- Canonical source: `main` at `a37c5d58d2139ba0021f9480d10f687d0332f5db`.
- Successful window protocol: `cfff8a3743d48212a21db3109a7aea5e465e30bb`.
- Causal audit: `cd7e02e7ddead6514cb82d01ce4a9fd6b00de0d9`.
- Explore This source: `066c36ea8c82661b77938ee88e3e0a10070ce494`.
- Beat This source: `b95c8ab0c58c2d9fcfd40508ae8dffbc05ac4f5c`.
- O2-250 adapter SHA-256: `36691be227b12124c60fefeb5540b2ab1abe30c06cd650c63712c7355900d35d`.
- Official Explore This fold-0 checkpoint SHA-256: `fa5373098252b0b216875fc07555b6802dcfde66d2eafbcb4197561cb2e2a9bc`.
- Qwen3.5-9B revision: `c202236235762e1c871ad0ccb60c8ee5ba337b9a`.

The previous 30-second 30/5/5 path achieved 72.04% beat and 68.71% downbeat
F50 on 59 development recordings. These are historical research results.
The clean branch must reproduce the real checkpoint and matched panel before
inheriting the claim.

## CPU verification

On PyTorch 2.5.1 CPU, using the pinned upstream source and random-weight
models (not official pretrained weights):

- At 250 and 1,500 frames, the legacy and clean Explore This V2 feature
  tensors and coordinates matched bit for bit.
- The legacy adapter state dictionary loaded strictly; adapter output and
  timestamp-interleaved embeddings matched bit for bit in float32, with a
  small synthetic LLM embedding table. The 4,096-dimensional production
  adapter has 3,139,066 parameters.
- Both native checkpoint loaders accepted generated upstream checkpoints.
  Beat This hidden features and optional native logits have matching shapes;
  the logits equal the upstream forward output (before the optional logits
  stream was removed from the paper implementation).
- Both original dataset classes loaded synthetic spectrograms and annotations;
  missing downbeat labels remained missing.
- Response-only CE, adapter updates, frozen parameter gradients, and
  window ownership passed CPU tests. A tiny randomly initialized genuine
  Qwen3.5 conditional-generation model ran forward, backward, and left-padded
  batched generation using Transformers 5.12.1.

These tests establish implementation contracts, not pretrained-model quality
or real checkpoint parity.

## Required server acceptance checks

1. Check the three upstream gitlinks and checkpoint hashes. Use the same
   Python/CUDA environment and the same authorized crops as the old runtime.
2. Compare the native V2 feature tensors, stream times and valid support; load
   O2-250 strictly and compare adapter outputs, ordered token embeddings,
   question IDs, answer IDs and response-only loss. Include short and long crops.
3. Replay matching grouped generation (four windows, left padding, greedy,
   512-token limit) with the same original prompts and feature coordinates.
   Compare output token IDs and event lists. Report deviations; do not silently
   change parsing or claim exact numerical parity. Rescore both sets of frozen
   predictions with the same scorer.
4. Run a short adapter training smoke test, including a finite nonzero adapter
   gradient, zero frozen-backbone gradients and a changing adapter parameter.
5. Repeat loading and the smoke test with the verified Beat This! checkpoint
   and any selected alternative LLM. Use the original upstream revisions from
   the concurrent experiments if they differ from the pins here.
6. Run the full matched development panel only after the smoke tests.

This branch removes historical experiments, caches, ablation toggles and custom
trainer machinery from the working tree. The previous commits, manifests and
results remain reachable through their own branches. No production default or
GTZAN protocol changes here. The clean parser requires aligned timestamps for
strict validity; continuous matching uses the standard mir_eval matcher.
