# Model inventory

| Candidate | Revision | Embedding width | Decision |
|---|---|---:|---|
| Qwen3.5-9B | c202236235762e1c871ad0ccb60c8ee5ba337b9a | 4096 | Fresh matched reference; cached BF16, one A6000 |
| Qwen3.8-27B | 37561816e66b5b9153b1b64c10968c18c1e6f4a0 | 5120 | Larger Qwen, cached BF16; two A6000s, balanced placement |
| Qwen3.5-4B | 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a | config recorded in snapshot | Smaller same generation family; Apache 2.0 |
| Mistral-7B-Instruct-v0.3 | c170c708c41dac9275d15a8fff4eca08d52bab71 | config recorded in snapshot | Different architecture; Apache 2.0 |

The cached 27B declares `Qwen3_5ForConditionalGeneration` / `qwen3_5` with 64 text layers; 9B declares the same class with 32. The 27B snapshot is labeled Qwen3.8, so its comparison is not a pure parameter-count intervention. Model revision, configuration, training data and tokenizer can all differ. The 27B weights occupy approximately 55.56 GB, versus 19.31 GB for 9B. Both use native BF16, with no CPU/disk offload allowed.

The public Qwen 4B and Mistral snapshots were selected after checking availability, license and tokenizer files. A gated Llama checkpoint was excluded because local weights were unavailable; cached Qwen2.5-1.5B was not preferred over the same-generation 4B. All model weights remain outside Git.
