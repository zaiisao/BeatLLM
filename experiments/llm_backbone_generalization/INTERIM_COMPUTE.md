# Interim compute measurements

Training update time only, multiplied by allocated GPU count; excludes loading, evaluation and discarded updates. Stage metrics use the fixed monitoring sample.

| Backbone | Update | GPU hours | Joint N | Beat F50 | Downbeat F50 |
|---|---:|---:|---:|---:|---:|
| qwen9 | 250 | 0.235 | 8 | 46.24 | 7.14 |
| qwen27 | 250 | 1.345 | 8 | 45.13 | 0.00 |
| qwen27 | 1000 | 5.420 | 8 | 46.59 | 15.13 |
| qwen27 | 2000 | 10.753 | 8 | 46.24 | 35.42 |
