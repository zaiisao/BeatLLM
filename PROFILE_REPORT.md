# BeatLLM profiling and focused evaluation optimization

## Scope

This work profiles the running Transformer and TCN arms and checks small evaluation optimizations on the separate `research/tcn-adapter-opt` branch. The training code, experiment configuration, precision, attention backend, checkpoints, and training jobs were left unchanged.

## Original implementation profile

Measurements used the project Python environment and synchronized CUDA timings on an RTX A6000. The representative five-second panel contains 279 examples and 59 exact crops; the 30-second panel contains 295 examples and the same 59 exact crops. Dataset construction took 141 ms, and cached model loading took about 4.02 seconds.

| Operation | Five seconds | Thirty seconds / five-second tracking window |
| --- | ---: | ---: |
| Warm spectrogram retrieval | 0.19 ms | 0.13–0.19 ms |
| Warm Explore This encoding | 13.9 ms | 29.2 ms for the full excerpt |
| Adapter forward | 1.80 ms | 1.80 ms per five-second window |
| Timestamp tokenization | 1.11 ms | 1.11 ms per window |
| Timestamp embedding lookup | 0.074 ms | 0.074 ms per window |
| Full music embedding construction | 2.58 ms | about 2–3 ms per window |
| Qwen prompt prefill | 447 ms | about 491 ms per window |
| Qwen generation, cold sample | 2.52 s for 58 tokens | generation dominates total time |

Warm audio and adapter work is small compared with Qwen generation. Explore This uses FP32 parameters and activations; the adapter also uses FP32. Qwen and its input embeddings use BF16. Both Qwen attention backends report SDPA. No precision or backend change was made. Loaded model memory was 17.56 GiB. The environment lacks `causal_conv1d` and `flash-linear-attention`; Transformers reported its slower PyTorch reference fallbacks. No package was installed.

Batch-size measurements on eight representative five-second prompts:

| Batch | Examples/s | Generated tokens/s | Peak allocated memory | Exact token matches vs batch 1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.568 | 21.4 | 18.25 GiB | 8/8 |
| 2 | 0.626 | 23.6 | 18.75 GiB | 8/8 |
| 4 | 0.890 | 33.6 | 19.74 GiB | 8/8 |
| 8 | 1.189 | 44.9 | 21.72 GiB | 8/8 |

Batch 8 is the fastest of these isolated five-second samples. A separate batch-8 check on one 30-second crop (three tracking tasks, eight windows each) matched the batch-4 reference exactly for prompt embeddings, generated token IDs, events, strict validity, and scores. End-to-end time was 17.34 s at batch 8 versus 17.11 s at batch 4 (0.99x), while profiled peak allocation rose from 19.83 GiB to 21.81 GiB. Batch 4 was retained because batch 8 provided no long-example speed gain. Short prompts with different lengths are sorted before batching so left padding is limited to similar prompt lengths. This affects generation grouping only; results are restored to their original rows.

The profiled response-only forward loss took 435 ms; the first backward took 1.82 s and the optimizer update 22.5 ms. The backward timing includes cold-start effects and is not presented as a steady-state throughput measurement. No training path was changed, so there is no training before/after speed claim. At the current snapshot, the original runs had reached steps 1,855 (Transformer) and 1,802 (TCN) after about 85 minutes, or roughly 0.36 and 0.35 updates/s including startup and validation. Their log snapshots are in `results/training-logs/`; both original training processes remain active with their original configs and checkpoints.

## Changes and parity

Evaluation now groups manifest rows by recording ID and exact crop coordinates. For each group it retrieves each task row, runs Explore This once, constructs the musical embeddings once per crop/window, and reuses those embeddings for its questions. For long excerpts, Explore This still processes the full excerpt once; five-second windows, one-second overlap, midpoint ownership, parsing, and event stitching remain unchanged. Distinct windows retain their own full-excerpt contextualized features.

On one representative five-second crop with four tasks, the old per-question path took 7.78 s and the grouped path took 4.39 s (1.77× faster). Token IDs including EOS, parsed events, strict validity, and scores matched for all four tasks. On one 30-second crop with three tracking tasks and eight windows per task, baseline time was 19.61 s and grouped time was 19.88 s (0.99×). All window prompt embeddings were bitwise equal; generated tokens, events, validity, and scores matched. This confirms redundant audio work is removed, but Qwen generation dominates and long-example end-to-end throughput did not improve in this sample.

The complete five-second step-1000 evaluations for both arms finished on the same 279-row panel (59 recordings; downbeat metrics have 57 eligible recordings). Raw prediction JSONL and summaries for steps 250 and 1,000 are included under `results/`. At step 1,000, recording-macro standalone 50 ms F1 was 0.584 vs 0.489 for beats and 0.476 vs 0.463 for downbeats (Transformer vs TCN). Joint 50 ms F1 was 0.545 vs 0.519 for beats and 0.286 vs 0.334 for downbeats. These are interim checkpoints, not a final architecture conclusion.

Paired recording-level TCN-minus-Transformer differences at step 1,000 were: standalone beat F1 −0.094 (59 recordings; approximate 95% normal CI −0.166 to −0.023), standalone downbeat F1 −0.013 (57; −0.092 to +0.065), joint beat F1 −0.026 (59; −0.097 to +0.045), and joint downbeat F1 +0.048 (57; −0.054 to +0.150). This mixed intermediate result does not meet the requested adoption criterion. Step-250 five-second results are preserved as well; no checkpoint was replaced. Full thirty-second and step-6000 evaluations remain part of the running research experiment.

## Code and checks

The production diff changes `beatllm/model.py`, `scripts/evaluate.py`, and `scripts/inference.py`. Their combined line count is 427, compared with 359 on `research/tcn-adapter` (+68 lines), reflecting explicit grouping and restoration of row order. No new dependency or persistent profiling utility was added.

The project test suite passes: 8 tests. `py_compile` and `git diff --check` pass. An initial test invocation without the upstream Beat This and Explore This source paths failed to import `explore_this`; rerunning with the project’s upstream `PYTHONPATH` passed all tests. The two step-1,000 full-panel evaluations took roughly 5–7 minutes each while the two training jobs continued on other GPUs.

## Recommendation

Keep the exact-crop reuse and independent-question batching. They provide a measured 1.77× improvement on the representative five-second group without changing outputs. Long thirty-second examples remain Qwen-generation-bound, so this change should not be presented as a long-context speedup. The production changes are suitable for review on the paper branch after the complete paired step-1000 evaluation and final experiment results are available.
