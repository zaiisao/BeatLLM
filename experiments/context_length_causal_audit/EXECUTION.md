# Execution

Branch: research/context-length-causal-audit. Base: the verified overnight research branch, commit cfff8a3743d48212a21db3109a7aea5e465e30bb. The audit runs in a separate checkout. Existing production files and checkpoints are unchanged.

The host exposed four A6000 GPUs; devices 1 and 3 were occupied. Devices 0 and 2 were selected for sequential frozen inference. The project Qwen Python environment reports CUDA available and torch 2.5.1+cu121. The installed Qwen implementation is Transformers 5.12.1. CUDA visibility is set per process; the model sees cuda:0. See provenance.json for checkpoint, source, and model shard hashes. No adapter training was performed. The historical position readout was reconstructed from the original training crops solely as a diagnostic; its predictions match the saved historical readout.

The projection cache lives outside Git at /tmp/beatllm-context-projections. The scripts resume completed rows by key and check configuration hashes. The frozen protocol and donor assignments are in protocol.json and donors.json. All model loads use offline mode. See research/context-length-causal-audit/README.md for commands. If reproducing, use an isolated checkout and check GPU occupancy first. Do not overwrite the published raw results.

The first launch exposed a local module name collision, tensor dimension and prompt reconstruction differences. These were corrected before the primary runs; incomplete exploratory outputs were moved outside the repository. Contracts include exact prompt IDs, projected tensor hashes, position and masking measurements, and cached versus prefill comparisons. An explicit physical text-position row is necessary for Qwen mask construction. Linear attention has convolution and recurrent state, so masking values and skipping physical state transitions are different interventions.

The main runs save raw token IDs, reference IDs and conditional log probabilities. The result files distinguish the fixed 59-recording panel, the 12-recording stratified subset, and the separate 23-recording broader panel. Full-history tests use four prespecified recordings. The broader panel is limited to available five-second development caches. No sealed datasets are used.

The first scope-control launch stopped after one row because the full adapter returned float32 while Qwen expects bfloat16. The scope runner now applies the same cast as compose_question_embeddings; the partial file was archived outside Git and the 36-row control was restarted. No model weights were changed.
