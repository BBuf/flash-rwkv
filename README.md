# FlashRWKV

FlashRWKV packages CUDA linear attention from [BlinkDL/RWKV-CUDA](https://github.com/BlinkDL/RWKV-CUDA) for use from PyTorch and Hugging Face model code. It grew out of [the RWKV5 Transformers integration](https://github.com/huggingface/transformers/pull/29095). Keeping the CUDA source inside the Python package lets a model import its operators directly.

## Install and call an operator

```sh
python -m pip install flash-rwkv
```

Importing the package builds the extensions using PyTorch's C++ extension loader. The environment needs CUDA-enabled PyTorch, a compatible CUDA toolkit with `nvcc`, a C++ compiler and Ninja. [Package on PyPI](https://pypi.org/project/flash-rwkv/) · [Build flags](flash_rwkv/rwkv6/wkv6_op.py)

| API | Implementation and examples |
| --- | --- |
| `rwkv5_cuda_linear_attention` | [RWKV5 test and reference formulas](tests/test_rwkv5_linear_attention.py). The [autograd wrapper](flash_rwkv/rwkv5/wkv5_op.py) computes gradients for receptance, key, value, decay and time-first. |
| `rwkv6_cuda_linear_attention` | [RWKV6 forward test](tests/test_rwkv6_linear_attention.py). The [RWKV6 wrapper](flash_rwkv/rwkv6/wkv6_op.py) returns the output and recurrent state. Its backward method returns `None` for all inputs. |

For RWKV6, the following call uses the layout in the checked-in test. It uses one sequence, 32 heads of width 64 and FP32 recurrent state.

```python
import torch
from flash_rwkv import rwkv6_cuda_linear_attention

q, k, v = [torch.randn(1, 54, 2048, device="cuda", dtype=torch.float16) for _ in range(3)]
w = torch.randn(1, 54, 2048, device="cuda")
u = torch.randn(32, 64, device="cuda", dtype=torch.float16)
state = torch.zeros(1, 32, 64, 64, device="cuda")
out, next_state = rwkv6_cuda_linear_attention(q, k, v, w, u, state)
```

### Continuing a sequence across calls

Use the FP32 state returned by the previous call directly. Both CUDA operators store it as `[batch, head, value, key]`. The [RWKV6 reference loop](tests/test_rwkv6_linear_attention.py) uses `[batch, head, key, value]` instead. Transpose its last two dimensions when converting between those representations. The dimensions are both 64, so a shape check alone cannot detect this mistake.

For a batch of 3 and 2 heads, the six CUDA blocks must access six distinct 64 × 64 matrices. Indexing by head alone made blocks 0, 2 and 4 overwrite the same matrix while leaving the corresponding states in batches 1 and 2 untouched. A single sequence with zero initial state misses this bug.

Run `PYTHONPATH=. python tests/test_batch_state.py` from this checkout to test both generations against an independent PyTorch recurrence, including nonzero input state and a 3 + 3 + 1 split. The test checks output and final state, verifies that the input state stays unchanged, and requires the split and unsplit results to agree exactly. No model or FLA installation is needed.

On one NVIDIA GB300 with PyTorch 2.15.0+cu134 and NVCC 13.4.59, all six batch-1 cases passed on both revisions. All twelve batch-3 cases failed on [13a4879](https://github.com/BBuf/flash-rwkv/commit/13a4879373cbed2e2e69a40bb23fb21ddff62d53) and passed with the fix. This covers FP32, FP16 and BF16 inputs with contiguous or transposed batch-3 state. [Test output excerpts](tests/batch-state-gb300.txt) cover forward only. Use the source checkout for this fix, as these results do not describe a package release.

## Read the archived RWKV6 forward traces

![Median GPU kernel-duration sums for the PyTorch loop, FLA chunk, FLA recurrent and FlashRWKV on an A800](profile/rwkv6-forward.png)

The 12 captures were collected on an NVIDIA A800-SXM4-80GB with batch 1, sequence length 54, 32 heads and head width 64. Each file contains one profiled forward step. For each file, sum the durations of all GPU events with category `kernel`. That includes kernels for input preparation, casts and attention. Host work and memcpy events are outside this sum. The three samples per mode are steps 1, 4 and 7 in that order.

| Implementation | GPU kernels per step | Per-step sums (µs) | Median (µs) |
| --- | ---: | --- | ---: |
| [PyTorch reference loop on GPU](profile/rwkv6_profile_result/hf) | 337 | 1,105 / 1,099 / 1,104 | 1,104 |
| [FLA chunk](profile/rwkv6_profile_result/chunk) | 20 | 113 / 111 / 117 | 113 |
| [FLA fused recurrent](profile/rwkv6_profile_result/recurrent) | 16 | 125 / 127 / 129 | 127 |
| [FlashRWKV CUDA](profile/rwkv6_profile_result/cuda) | 7 | 124 / 125 / 124 | 124 |

### Why can 129 µs of kernels span 22.5 ms?

Run `python profile/summarize_traces.py --timeline` for all 12 files. Compare three different quantities in the FLA recurrent captures, in µs.

| Step | Kernel sum | First kernel start to last end | Longest gap between kernels | Host ProfilerStep |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 125 | 4,389 | 1,112 | 5,265 |
| 4 | 127 | 4,043 | 999 | 4,780 |
| [7](profile/rwkv6_profile_result/recurrent/worker0.1714447661631554849.pt.trace.json) | 129 | 22,522 | 19,734 | 23,250 |

All three steps launch 16 kernels. The last step has almost the same kernel sum, yet the time from the first kernel start to the last end grows more than fivefold relative to step 4. A CPU `aten::log_sigmoid` event overlaps 19,044 µs of that gap. Its nested events cover some of the same time. The overlap locates a place to investigate and cannot establish which operation caused the gap.

The script merges overlapping kernel intervals before measuring coverage and gaps. In these files the union equals the sum. On concurrent streams a sum can count time twice. Gaps mean no recorded kernel in this capture, which leaves room for copies, host work and activity outside the trace. The host step also includes input preparation. To test a hypothesis about submission delays, move random input creation outside the step and time repeated forwards separately from profiling.

The driver starts with FP16 q/k/v and FP32 state. The FLA branches cast q/k/v to FP32 and rearrange them. The archived CUDA trace passed a flattened time-first tensor to the [then-current interface](https://github.com/BBuf/flash-rwkv/blob/31c2989baed5/flash_rwkv/rwkv6/wkv6_op.py). Today's RWKV6 wrapper takes it as `[heads, head_width]`. These numbers describe historical GPU activity during forward. Wall-clock throughput, backward performance and numerical agreement require their own measurements.

Recompute the table locally with `python profile/summarize_traces.py`. To capture a new trace, the [profiling script](profile/profile_rwkv6_linear_attention.py) requires the CUDA extension and an FLA checkout providing the imported RWKV6 APIs. For example, run `python profile/profile_rwkv6_linear_attention.py cuda --output-dir ./traces`.

## Measuring the cost of carrying state

How much work repeats when a 1,024-token prompt is split into 32-token chunks? On one GB300, 32 chained RWKV6 calls took 1,997 µs per sequence versus 1,021 µs for one call. Both outputs and final state matched. [Reproduce the chunk experiment](profile/chunk-timing.md) to compare four chunk sizes, inspect all 64 measurements and separate prompt processing from token generation.

## Release history

- Released `v0.2.0` on 2024.4.6, supported the RWKV5 model, and providing the `rwkv5_cuda_linear_attention` API.
- Released `v0.2.1` on 2024.4.22, applied `rwkv5_cuda_linear_attention` to [rwkv-5-world-1b5](https://huggingface.co/RWKV/rwkv-5-world-1b5) and [rwkv-5-world-3b](https://huggingface.co/RWKV/rwkv-5-world-3b) .
- Released `v0.3.0` on 2024.5.3, supported the RWKV6 model, and providing the `rwkv6_cuda_linear_attention` API.
- Applied `rwkv6_cuda_linear_attention` to [rwkv-6-world-3b](https://huggingface.co/RWKV/rwkv-6-world-3b) and [rwkv-6-world-7b](https://huggingface.co/RWKV/rwkv-6-world-7b) .
