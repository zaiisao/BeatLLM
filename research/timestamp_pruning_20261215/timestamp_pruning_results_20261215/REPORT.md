# Frozen-Qwen timestamp pruning

Full-text validation gate: True. Selection based only on validation; test wording and sparse values held out.

Norm policy: match. All Qwen parameters frozen. Feature masking retains sequence length; only packing reduces positions.

| Condition | Split | Scalar exact | Point exact | Earlier A/B | List F50 | Valid | Positions |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | val | 1.000 | 1.000 | 1.000 | 0.989 | 1.000 | 103.6 |
| shared_k3072 | val | 1.000 | 1.000 | 1.000 | 0.995 | 1.000 | 103.6 |
| shared_k3072_random0 | val | 1.000 | 1.000 | 1.000 | 0.995 | 1.000 | 103.6 |
| shared_k3072_random1 | val | 1.000 | 1.000 | 1.000 | 0.994 | 1.000 | 103.6 |
| shared_k3072_magnitude | val | 1.000 | 1.000 | 1.000 | 0.989 | 1.000 | 103.6 |
| shared_k2048 | val | 1.000 | 1.000 | 1.000 | 0.988 | 1.000 | 103.6 |
| shared_k2048_random0 | val | 1.000 | 1.000 | 1.000 | 0.982 | 1.000 | 103.6 |
| shared_k2048_random1 | val | 1.000 | 0.958 | 1.000 | 0.953 | 1.000 | 103.6 |
| shared_k2048_magnitude | val | 1.000 | 1.000 | 1.000 | 0.989 | 1.000 | 103.6 |
| shared_k1024 | val | 1.000 | 1.000 | 1.000 | 0.994 | 1.000 | 103.6 |
| shared_k1024_random0 | val | 0.542 | 0.792 | 0.750 | 0.556 | 1.000 | 103.6 |
| shared_k1024_random1 | val | 0.750 | 0.792 | 1.000 | 0.899 | 1.000 | 103.6 |
| shared_k1024_magnitude | val | 1.000 | 1.000 | 1.000 | 0.995 | 1.000 | 103.6 |
| shared_k512 | val | 1.000 | 1.000 | 1.000 | 0.963 | 1.000 | 103.6 |
| shared_k512_random0 | val | 0.000 | 0.000 | 0.500 | 0.012 | 0.906 | 103.6 |
| shared_k512_random1 | val | 0.000 | 0.000 | 0.583 | 0.000 | 0.969 | 103.6 |
| shared_k512_magnitude | val | 1.000 | 1.000 | 1.000 | 0.994 | 1.000 | 103.6 |
| shared_k256 | val | 0.292 | 0.500 | 0.500 | 0.213 | 0.979 | 103.6 |
| shared_k256_random0 | val | 0.000 | 0.000 | 0.583 | 0.000 | 0.979 | 103.6 |
| shared_k256_random1 | val | 0.000 | 0.000 | 0.375 | 0.000 | 0.948 | 103.6 |
| shared_k256_magnitude | val | 1.000 | 0.958 | 1.000 | 0.989 | 1.000 | 103.6 |
| shared_k128 | val | 0.000 | 0.000 | 0.500 | 0.000 | 0.906 | 103.6 |
| shared_k128_random0 | val | 0.000 | 0.000 | 0.458 | 0.000 | 0.917 | 103.6 |
| shared_k128_random1 | val | 0.000 | 0.000 | 0.458 | 0.000 | 0.812 | 103.6 |
| shared_k128_magnitude | val | 0.708 | 0.917 | 0.917 | 0.828 | 0.990 | 103.6 |
| shared_k64 | val | 0.000 | 0.000 | 0.542 | 0.000 | 0.948 | 103.6 |
| shared_k64_random0 | val | 0.000 | 0.000 | 0.375 | 0.010 | 0.917 | 103.6 |
| shared_k64_random1 | val | 0.000 | 0.000 | 0.500 | 0.009 | 0.833 | 103.6 |
| shared_k64_magnitude | val | 0.292 | 0.833 | 0.625 | 0.648 | 0.990 | 103.6 |
| shared_k32 | val | 0.000 | 0.000 | 0.625 | 0.017 | 0.938 | 103.6 |
| shared_k32_random0 | val | 0.000 | 0.000 | 0.458 | 0.000 | 0.969 | 103.6 |
| shared_k32_random1 | val | 0.000 | 0.000 | 0.458 | 0.009 | 0.812 | 103.6 |
| shared_k32_magnitude | val | 0.167 | 0.375 | 0.375 | 0.288 | 0.927 | 103.6 |
| role_k3072 | val | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 103.6 |
| role_k3072_random0 | val | 1.000 | 1.000 | 1.000 | 0.994 | 1.000 | 103.6 |
| role_k3072_random1 | val | 1.000 | 1.000 | 1.000 | 0.995 | 1.000 | 103.6 |
| role_k3072_magnitude | val | 1.000 | 1.000 | 1.000 | 0.989 | 1.000 | 103.6 |
| role_k2048 | val | 0.917 | 0.958 | 0.792 | 0.975 | 1.000 | 103.6 |
| role_k2048_random0 | val | 1.000 | 1.000 | 1.000 | 0.992 | 1.000 | 103.6 |
| role_k2048_random1 | val | 1.000 | 0.958 | 1.000 | 0.979 | 1.000 | 103.6 |
| role_k2048_magnitude | val | 1.000 | 1.000 | 1.000 | 0.989 | 1.000 | 103.6 |
| role_k1024 | val | 0.667 | 0.500 | 0.625 | 0.451 | 0.948 | 103.6 |
| role_k1024_random0 | val | 0.083 | 0.667 | 0.667 | 0.247 | 0.906 | 103.6 |
| role_k1024_random1 | val | 0.458 | 0.958 | 1.000 | 0.657 | 0.979 | 103.6 |
| role_k1024_magnitude | val | 1.000 | 1.000 | 1.000 | 0.995 | 1.000 | 103.6 |
| role_k512 | val | 0.625 | 0.500 | 0.500 | 0.625 | 0.990 | 103.6 |
| role_k512_random0 | val | 0.000 | 0.000 | 0.667 | 0.000 | 0.969 | 103.6 |
| role_k512_random1 | val | 0.000 | 0.000 | 0.583 | 0.010 | 0.969 | 103.6 |
| role_k512_magnitude | val | 1.000 | 1.000 | 1.000 | 0.994 | 1.000 | 103.6 |
| role_k256 | val | 0.333 | 0.375 | 0.458 | 0.193 | 0.948 | 103.6 |
| role_k256_random0 | val | 0.000 | 0.000 | 0.417 | 0.017 | 0.979 | 103.6 |
| role_k256_random1 | val | 0.000 | 0.000 | 0.458 | 0.000 | 0.938 | 103.6 |
| role_k256_magnitude | val | 1.000 | 1.000 | 1.000 | 0.958 | 1.000 | 103.6 |
| role_k128 | val | 0.000 | 0.000 | 0.542 | 0.000 | 0.990 | 103.6 |
| role_k128_random0 | val | 0.000 | 0.000 | 0.292 | 0.007 | 0.865 | 103.6 |
| role_k128_random1 | val | 0.000 | 0.000 | 0.542 | 0.008 | 0.969 | 103.6 |
| role_k128_magnitude | val | 0.875 | 0.917 | 0.917 | 0.867 | 1.000 | 103.6 |
| role_k64 | val | 0.000 | 0.000 | 0.458 | 0.012 | 0.990 | 103.6 |
| role_k64_random0 | val | 0.000 | 0.000 | 0.542 | 0.000 | 0.823 | 103.6 |
| role_k64_random1 | val | 0.000 | 0.000 | 0.417 | 0.010 | 0.792 | 103.6 |
| role_k64_magnitude | val | 0.458 | 0.833 | 0.708 | 0.591 | 0.969 | 103.6 |
| role_k32 | val | 0.000 | 0.000 | 0.417 | 0.000 | 0.865 | 103.6 |
| role_k32_random0 | val | 0.000 | 0.000 | 0.417 | 0.000 | 0.781 | 103.6 |
| role_k32_random1 | val | 0.000 | 0.000 | 0.417 | 0.000 | 0.875 | 103.6 |
| role_k32_magnitude | val | 0.125 | 0.292 | 0.458 | 0.222 | 0.948 | 103.6 |
| baseline | test | 1.000 | 1.000 | 1.000 | 0.995 | 1.000 | 106.4 |
| shared_k1024 | test | 0.958 | 1.000 | 1.000 | 0.995 | 1.000 | 106.4 |
| shared_k1024_random0 | test | 0.667 | 0.667 | 0.750 | 0.556 | 0.990 | 106.4 |
| shared_k1024_random1 | test | 0.458 | 0.833 | 1.000 | 0.836 | 0.990 | 106.4 |
| shared_k1024_magnitude | test | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 106.4 |
| role_k3072 | test | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 106.4 |
| role_k3072_random0 | test | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 106.4 |
| role_k3072_random1 | test | 1.000 | 1.000 | 1.000 | 0.995 | 1.000 | 106.4 |
| role_k3072_magnitude | test | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 106.4 |
| baseline | extrapolation | 1.000 | 0.917 | 1.000 | 1.000 | 1.000 | 107.4 |
| shared_k1024 | extrapolation | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 107.4 |
| shared_k1024_random0 | extrapolation | 0.667 | 0.583 | 0.708 | 0.511 | 0.969 | 107.4 |
| shared_k1024_random1 | extrapolation | 0.583 | 0.958 | 1.000 | 0.961 | 1.000 | 107.4 |
| shared_k1024_magnitude | extrapolation | 1.000 | 0.958 | 1.000 | 1.000 | 1.000 | 107.4 |
| role_k3072 | extrapolation | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 107.4 |
| role_k3072_random0 | extrapolation | 1.000 | 0.958 | 1.000 | 1.000 | 1.000 | 107.4 |
| role_k3072_random1 | extrapolation | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 107.4 |
| role_k3072_magnitude | extrapolation | 1.000 | 0.917 | 1.000 | 1.000 | 1.000 | 107.4 |
| baseline | dense | — | 1.000 | — | 0.999 | 1.000 | 6140.8 |
| shared_k1024 | dense | — | 0.917 | — | 1.000 | 1.000 | 6140.8 |
| shared_k1024_random0 | dense | — | 0.167 | — | 0.615 | 0.875 | 6140.8 |
| role_k3072 | dense | — | 1.000 | — | 0.996 | 1.000 | 6140.8 |
| role_k3072_random0 | dense | — | 1.000 | — | 1.000 | 1.000 | 6140.8 |

## Independent short-panel gate (descriptive; not formal noninferiority)

- shared_k1024: False (same 2.0% tolerance and 85.0% baseline floor as validation).
- role_k3072: True (same 2.0% tolerance and 85.0% baseline floor as validation).

Packing: skipped: --no-merge or no role-mask passing gate with k <= width/6.

See selection.json, metrics.json (duration and metric breakdown), paired_bootstrap.json, predictions.jsonl and training.jsonl. Small panels provide screening evidence, not a noninferiority proof. Dense target timestamps are held out but non-target addresses may overlap training. No audio evaluated.
