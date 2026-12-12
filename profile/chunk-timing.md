# How much does it cost to carry RWKV6 state across calls?

Take the same 1,024 input tokens. In one run, give them to the CUDA wrapper all at once. In the other runs, pass the state from one call to the next, using 32, 8 or 1 token per call. All inputs are available in advance. This models a choice during prompt processing. A generator waiting for the next token cannot combine future tokens this way.

## Results on one NVIDIA GB300

Each cell is the median time for **one complete sequence**, in microseconds. Eight measurements each average ten repetitions. All chunked outputs and final states matched the single-call result with zero tolerance before timing.

| Sequence length | 1 token per call | 8 tokens | 32 tokens | Entire sequence |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 7,932.50 | 990.31 | 257.76 | 143.32 |
| 1,024 | 63,962.70 | 7,992.56 | 1,997.06 | 1,021.10 |

[64 raw measurements](chunk-gb300.csv) · [Timing loop](chunk_timing.py) · [Check trial coverage and recompute medians](summarize_chunks.py)

The 1,024-token sequence takes 32 calls at chunk size 32. Their combined time is 1,997 µs, roughly 62 µs per call. A single call for all tokens takes 1,021 µs. Which costs repeat on each call?

- The [Python wrapper](../flash_rwkv/rwkv6/wkv6_op.py) transforms the time decay, allocates output and clones FP32 state. Each state has 32 × 64 × 64 elements, or 512 KiB at batch 1. Calling the wrapper 1,024 times clones 512 MiB worth of state, counting only the logical size of the copies.
- The [CUDA kernel](../flash_rwkv/rwkv6/wkv6_kernel.cu) reads state, iterates over tokens and writes the updated matrix at the end. Within a call, neighboring tokens share that loop. Between calls, the state passes through a tensor.
- Event timing includes gaps while Python submits more work. The experiment changes several costs together and does not identify the dominant one. Logical copy volume does not measure DRAM traffic.

## Reproduce

Use a source checkout. The recorded run used [13a4879](https://github.com/BBuf/flash-rwkv/commit/13a4879373cbed2e2e69a40bb23fb21ddff62d53), PyTorch 2.15.0+cu134, driver 590.48.01 and NVCC 13.4.59. The wrapper builds its extensions at import. No model weights or FLA checkout are required.

```sh
# From the repository root, CPU only
python profile/summarize_chunks.py

# On a CUDA system
PYTHONPATH=. python profile/chunk_timing.py local.csv
python profile/summarize_chunks.py local.csv
```

The benchmark uses batch 1, 32 heads, width 64 and seed 123. Receptance, key, value and time-first are FP16. Initial state and decay inputs are FP32. Each repetition starts from the same nonzero state. The input views, reference result, equality checks and three warmup sequences per configuration are prepared outside timing. Trials alternate ascending and descending chunk order. Two CUDA events bracket ten sequences. Output concatenation is used only for validation.

These measurements cover one operator in eager inference mode. They omit sampling, tokenization, model layers and input preparation. They do not establish accuracy against an independent recurrence or performance on other devices. The archived A800 numbers use a different workload and count kernel durations only.
