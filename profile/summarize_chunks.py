"""Reproduce the chunk experiment table using just the standard library."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(path):
    samples = defaultdict(dict)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            t, size, calls, trial = (int(row[k]) for k in ("tokens", "chunk", "calls", "trial"))
            us = float(row["mean_sequence_us"])
            if t not in (128, 1024) or size not in (1, 8, 32, t) or calls * size != t:
                raise ValueError(f"unexpected token, chunk or call count: {row}")
            if trial in samples[t, size] or not math.isfinite(us) or us <= 0:
                raise ValueError(f"duplicate trial or invalid measurement: {row}")
            samples[t, size][trial] = us
    for t in (128, 1024):
        for size in (1, 8, 32, t):
            data = samples[t, size]
            if set(data) != set(range(1, 9)):
                raise ValueError(f"expected trials 1..8 for T={t}, chunk={size}")
            times = data.values()
            yield t, size, t // size, min(times), median(times), max(times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?",
                        default=Path(__file__).with_name("chunk-gb300.csv"))
    args = parser.parse_args()
    print("tokens | chunk | calls | min (us) | median (us) | max (us)")
    for t, size, calls, low, mid, high in summarize(args.csv):
        print(f"{t} | {size} | {calls} | {low:.2f} | {mid:.2f} | {high:.2f}")
