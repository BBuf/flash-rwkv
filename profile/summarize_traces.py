"""Summarize the archived RWKV6 forward traces without PyTorch or a GPU."""

import json
from pathlib import Path
from statistics import median


if __name__ == "__main__":
    archive = Path(__file__).with_name("rwkv6_profile_result")
    print("Mode       GPU kernels per trace   Sum of kernel durations (us)   Median (us)")
    for mode in ("hf", "chunk", "recurrent", "cuda"):
        counts = []
        durations = []
        for path in sorted((archive / mode).glob("*.pt.trace.json")):
            trace = json.loads(path.read_text())
            kernels = [event for event in trace["traceEvents"]
                       if event.get("cat") == "kernel" and event.get("ph") == "X"]
            if not kernels:
                raise ValueError(f"No timed GPU kernels in {path}")
            counts.append(len(kernels))
            durations.append(sum(event["dur"] for event in kernels))
        if not durations:
            raise ValueError(f"No archived traces for {mode}")
        print(f"{mode:<10} {str(counts):<23} {str(durations):<30} {median(durations):g}")
