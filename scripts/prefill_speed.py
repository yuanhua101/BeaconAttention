"""Compare all paired requests from scripts/ruler.sh, including slow requests."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def read_times(directory, tasks):
    times = {}
    for task in tasks:
        path = directory / (task + ".jsonl")
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                key = (task, row["index"])
                seconds = float(row["prefill_seconds"])
                if key in times or not math.isfinite(seconds) or seconds <= 0:
                    raise ValueError(f"Duplicate sample or invalid timing in {path}: {key}")
                digest = hashlib.sha256(row["input"].encode()).digest()
                times[key] = (digest, row["prompt_tokens"], seconds)
        if sum(k[0] == task for k in times) != 32:
            raise ValueError(f"Expected 32 samples in {path}")
    return times


def main(root=Path("runs/ruler")):
    config = Path(__file__).resolve().parents[1] / "configs/ruler_files.json"
    files = json.loads(config.read_bytes())
    print("length  requests  mode  mean_seconds  speedup")
    for length in (16384, 32768, 65536, 131072):
        tasks = sorted(p.split("/")[1] for p in files if p.startswith(f"{length}/"))
        if len(tasks) != 13:
            raise ValueError(f"Expected 13 tasks for {length}")
        for run in ("full", "tau0.15", "tau0.2"):
            mode = "full_attention" if run == "full" else "per_layer"
            data = read_times(root / run / mode / "ruler_onelaygain" / str(length), tasks)
            prompts = {key: row[:2] for key, row in data.items()}
            seconds = mean(row[2] for row in data.values())
            if run == "full":
                reference, dense = prompts, seconds
            elif prompts != reference:
                raise ValueError(f"Different samples, prompts or token counts at {length}: {run}")
            print(f"{length}  {len(data)}  {run}  {seconds:.4f}  {dense/seconds:.4f}x")


if __name__ == "__main__":
    main()
