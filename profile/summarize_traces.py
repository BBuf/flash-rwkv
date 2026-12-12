"""Summarize the archived RWKV6 forward traces without PyTorch or a GPU."""

import argparse
import json
from pathlib import Path
from statistics import median


def timeline(events):
    timed = [e for e in events if e.get("ph") == "X"]
    kernels = sorted((e["ts"], e["ts"] + e["dur"]) for e in timed
                     if e.get("cat") == "kernel")
    if not kernels:
        raise ValueError("no timed GPU kernels")
    if any(end < start for start, end in kernels):
        raise ValueError("negative kernel duration")
    steps = [e for e in timed if e.get("name", "").startswith("ProfilerStep#")]
    if len(steps) != 1:
        raise ValueError(f"expected one ProfilerStep marker, got {len(steps)}")
    step = steps[0]
    first = right = kernels[0][0]
    gap_start = gap_end = first
    covered = 0
    for start, end in kernels:
        if start - right > gap_end - gap_start:
            gap_start, gap_end = right, start
        # Advance the right edge only. Concurrent or nested events may overlap.
        covered += max(0, end - max(right, start))
        right = max(right, end)

    overlap, name = 0, "-"
    for e in timed:
        if e.get("cat") == "cpu_op":
            duration = min(gap_end, e["ts"] + e["dur"]) - max(gap_start, e["ts"])
            if duration > overlap:
                overlap, name = duration, e["name"]
    return dict(step=int(step["name"].split("#")[1]), count=len(kernels),
                total=sum(end - start for start, end in kernels), covered=covered,
                span=right - first, gap=gap_end - gap_start,
                step_us=step["dur"], cpu=name, overlap=overlap)


def read_mode(directory):
    rows = []
    for path in directory.glob("*.pt.trace.json"):
        try:
            rows.append(timeline(json.loads(path.read_text())["traceEvents"]))
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    rows.sort(key=lambda row: row["step"])
    if [row["step"] for row in rows] != [1, 4, 7]:
        raise ValueError(f"{directory}: expected archived steps 1, 4 and 7 exactly once")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeline", action="store_true", help="show per-step kernel coverage and gaps")
    args = parser.parse_args()
    archive = Path(__file__).with_name("rwkv6_profile_result")
    if args.timeline:
        print("Mode       Step Count   Sum Union  Span   Gap HostStep  CPU overlap (us)")
    else:
        print("Mode       GPU kernels per trace   Sum of kernel durations (us)   Median (us)")
    for mode in ("hf", "chunk", "recurrent", "cuda"):
        rows = read_mode(archive / mode)
        if args.timeline:
            for row in rows:
                print(("{:<10} {step:>4} {count:>5} {total:>5} {covered:>5} {span:>5} {gap:>5}"
                       " {step_us:>8}  {cpu} {overlap}").format(mode, **row))
        else:
            counts = [row["count"] for row in rows]
            durations = [row["total"] for row in rows]
            print(f"{mode:<10} {str(counts):<23} {str(durations):<30} {median(durations):g}")
