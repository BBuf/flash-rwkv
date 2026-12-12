"""Time the RWKV6 operator on the same sequence split into different chunk sizes.

Run from the repository root with PYTHONPATH=. The CSV is written separately
because building the PyTorch extensions can print compiler output to stdout.
"""
import argparse
import csv
from pathlib import Path

import torch

from flash_rwkv import rwkv6_cuda_linear_attention as forward


def execute(chunks, first, initial, *, collect=False):
    state = initial
    outputs = []
    for r, k, v, decay in chunks:
        y, state = forward(r, k, v, decay, first, state)
        if collect:
            outputs.append(y)
    if collect:
        return torch.cat(outputs, dim=1), state


@torch.inference_mode()
def benchmark(writer, length):
    heads, width = 32, 64
    shape = (1, length, heads * width)
    torch.manual_seed(123)
    qkv = [torch.randn(shape, device="cuda", dtype=torch.float16) for _ in range(3)]
    decay = torch.randn(shape, device="cuda")
    first = torch.randn((heads, width), device="cuda", dtype=torch.float16)
    initial = torch.randn((1, heads, width, width), device="cuda")
    expected = forward(*qkv, decay, first, initial)
    plans = {}
    for size in (1, 8, 32, length):
        # B=1 makes each time slice contiguous. Prepare all views before timing.
        chunks = list(zip(*(x.split(size, dim=1) for x in (*qkv, decay))))
        actual = execute(chunks, first, initial, collect=True)
        for out, ref in zip(actual, expected):
            torch.testing.assert_close(out, ref, atol=0, rtol=0)
        plans[size] = chunks
        for _ in range(3):
            execute(chunks, first, initial)

    torch.cuda.synchronize()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    end.record()
    end.synchronize()
    for trial in range(8):
        order = list(plans)
        if trial % 2:
            order.reverse()
        for size in order:
            chunks = plans[size]
            start.record()
            for _ in range(10):
                execute(chunks, first, initial)
            end.record()
            end.synchronize()
            us = start.elapsed_time(end) * 1000 / 10
            writer.writerow([length, size, len(chunks), trial + 1, f"{us:.4f}"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["tokens", "chunk", "calls", "trial", "mean_sequence_us"])
        for length in (128, 1024):
            benchmark(writer, length)
