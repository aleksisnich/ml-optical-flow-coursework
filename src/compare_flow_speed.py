import csv
from pathlib import Path

base = Path("results/batch_benchmark")

paths = {
    "fast": base / "optical_flow_results_fast/pilot_10_shared_flow_timing.csv",
    "half": base / "optical_flow_results_half/pilot_10_shared_flow_timing.csv"
}

data = {}

for name, path in paths.items():
    with path.open(encoding="utf-8-sig", newline="") as f:
        data[name] = {
            row["sequence"]: row
            for row in csv.DictReader(f)
        }

common = sorted(set(data["fast"]) & set(data["half"]))

print("COMPARISON ON COMMON SCENES")
print("=" * 85)

total_fast = 0.0
total_half = 0.0
total_pairs = 0

for seq in common:
    a = data["fast"][seq]
    b = data["half"][seq]

    na = int(a["pairs_computed"])
    nb = int(b["pairs_computed"])

    if na != nb:
        print(f"SKIPPED {seq}: different frame counts ({na} vs {nb})")
        continue

    ms_fast = float(a["mean_flow_ms"])
    ms_half = float(b["mean_flow_ms"])

    total_fast += ms_fast * na
    total_half += ms_half * nb
    total_pairs += na

    print(
        f"{seq}: pairs={na}, "
        f"fast={ms_fast:.1f} ms, "
        f"half={ms_half:.1f} ms, "
        f"speedup={ms_fast/ms_half:.2f}x"
    )

if total_pairs:
    mean_fast = total_fast / total_pairs
    mean_half = total_half / total_pairs

    print("\nWEIGHTED RESULTS")
    print(f"Frame pairs: {total_pairs}")
    print(f"Full resolution: {mean_fast:.2f} ms")
    print(f"Half resolution: {mean_half:.2f} ms")
    print(f"Speedup: {mean_fast/mean_half:.2f}x")
else:
    print("No matching complete scenes found.")