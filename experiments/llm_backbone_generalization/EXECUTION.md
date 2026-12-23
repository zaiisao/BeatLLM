# Execution

Worktree: /tmp/beatllm-llm-backbone-generalization. GPU locks: /tmp/beatllm-gpu-leases/<GPU-UUID>.lock, held with exclusive flock for the entire subprocess. Check nvidia-smi before acquisition. Do not interrupt other processes. GPU 0 and 2 were initially idle. GPU 3 later became available for Qwen9; GPU 1 remained leased by the separate encoder study, so Qwen4 and Mistral wait for its lease. The adaptive scheduler uses shared GPU leases and allows either GPU 1 or 3 for Qwen4 and Mistral once available.

Use the project Qwen Python environment:

~~~sh
export PY=/home/sogang/mnt/db_1/anaconda3/envs/qwen/bin/python
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
"$PY" research/llm-backbone-generalization/lease.py --gpus 0,2 --min-free-mib 40000 --wait -- "$PY" -u research/llm-backbone-generalization/train.py --model qwen27
"$PY" research/llm-backbone-generalization/lease.py --gpus 0 --min-free-mib 40000 --wait -- "$PY" -u research/llm-backbone-generalization/train.py --model qwen9
"$PY" research/llm-backbone-generalization/lease.py --gpus 0 --min-free-mib 40000 --wait -- "$PY" -u research/llm-backbone-generalization/inference.py --model qwen9 --step 3000
"$PY" research/llm-backbone-generalization/score.py --raw /tmp/beatllm-backbone-study/logs/eval_qwen9_3000_full.jsonl --name qwen9
~~~

To run the coordinated campaign, launch `parallel_campaign.py --after-pid <qwen27-lease-pid>` after starting the Qwen27 lease, then `post.py --after-pid <campaign-pid>`, `sync.py --watch --push`, and `finalize.py --after-pid <post-pid> --sync-pid <sync-pid>`. The scheduler uses GPU 3 for Qwen9 and O2, GPU 1 for Qwen4 and Mistral, and GPUs 0 and 2 for Qwen27. All jobs acquire the shared lease first.

For single GPU backbones use `--gpus 0`; for 27B use `--gpus 0,2`. Substitute model names as appropriate. Checkpoints, optimizer states and live logs are under /tmp/beatllm-backbone-study. Resume training with `--resume` from the most recent 250-update checkpoint; discard log lines beyond that checkpoint before resuming. Inference is resumable by index and mode. Copy completed logs and adapter-only checkpoints to the experiment artifact store before cleanup. Model weights are never copied into Git.

The initial Qwen4 launch on GPU 3 was stopped before its first checkpoint when GPU 1 remained reserved by the encoder study, to prioritize the matched Qwen9 reference on GPU 3. Its partial log is retained in the isolated log directory as qwen4_switched_gpu_aborted.jsonl. The queued Qwen4 run restarts from the common seed and does not use those updates.

The running adaptive scheduler is `adaptive_campaign.py --qwen9-lease <pid> --qwen27-lease <pid>`. It waits for the existing training leases, evaluates Qwen9 and O2 on GPU 3, and assigns Qwen4 and Mistral to either GPU 1 or 3 using per-task locks. Start the postprocessor and final verifier as above.

GPU 3 was released for the user’s PhysMARD smoke test. Qwen9 resumes from update 500 with its saved optimizer and RNG state; the interrupted updates through 553 are archived for provenance and excluded from the resumed training log. Do not reacquire GPU 3 until the user releases it. The independent Qwen27 lane continues on GPUs 0 and 2.

Published compressed records can be restored for inspection with `python research/llm-backbone-generalization/restore_artifacts.py --root /tmp/beatllm-backbone-study-restored`. This does not restore optimizer state or overwrite existing files. Reporting scripts use the original study root; point a separate copy of the scripts at the restored root if needed.
