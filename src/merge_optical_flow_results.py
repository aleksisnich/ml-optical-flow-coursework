import csv
from pathlib import Path
from collections import Counter

base = Path("results/batch_benchmark")
old = base / "optical_flow_results_half"
new = base / "optical_flow_results_half_remaining"
out = base / "optical_flow_results_final"
out.mkdir(parents=True, exist_ok=True)

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)

def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

_, old_timing = read_csv(old / "full_shared_flow_timing.csv")
_, new_timing = read_csv(new / "full_shared_flow_timing.csv")

old_scenes = {r["sequence"] for r in old_timing}
new_scenes = {r["sequence"] for r in new_timing}

if old_scenes & new_scenes:
    raise RuntimeError("Обнаружены повторно обработанные сцены")

print("Завершённые сцены первой части:", len(old_scenes))
print("Завершённые сцены второй части:", len(new_scenes))

merged = {}

for filename in (
    "full_summary.csv",
    "full_frames.csv",
    "full_shared_flow_timing.csv"
):
    fields1, rows1 = read_csv(old / filename)
    fields2, rows2 = read_csv(new / filename)

    if fields1 != fields2:
        raise RuntimeError(f"Разные столбцы: {filename}")

    # Исключаем частичные результаты пятой сцены
    # из первого, прерванного запуска.
    rows1 = [r for r in rows1 if r["sequence"] in old_scenes]
    rows2 = [r for r in rows2 if r["sequence"] in new_scenes]

    rows = rows1 + rows2
    merged[filename] = (fields1, rows)

summary = merged["full_summary.csv"][1]
frames = merged["full_frames.csv"][1]
timing = merged["full_shared_flow_timing.csv"][1]

def key(row):
    return (
        row["sequence"],
        row["target_id"],
        row["class_id"],
        row["run_id"],
        row["method"]
    )

summary_keys = [key(r) for r in summary]
counts = Counter(summary_keys)

if len(summary) != 1552 or any(v != 1 for v in counts.values()):
    raise RuntimeError(
        f"Неверное количество/дубликаты: {len(summary)} результатов"
    )

expected_methods = {
    "lk", "lk_ransac", "farneback", "farneback_center"
}

_, eligible = read_csv(base / "eligible_tracks.csv")
expected = {
    (
        r["sequence"],
        r["target_id"],
        r["class_id"],
        r["run_id"],
        method
    )
    for r in eligible
    for method in expected_methods
}

if set(summary_keys) != expected:
    raise RuntimeError(
        "Набор результатов не совпадает с eligible_tracks.csv"
    )

frame_counts = Counter(key(r) for r in frames)

if set(frame_counts) != expected:
    raise RuntimeError("Есть пропущенные или лишние покадровые результаты")

for r in summary:
    if frame_counts[key(r)] != int(r["frames"]):
        raise RuntimeError(f"Не совпадает число кадров: {key(r)}")

if len(timing) != 7:
    raise RuntimeError(f"Ожидалось 7 сцен, получено {len(timing)}")

for filename, (fields, rows) in merged.items():
    path = out / filename
    write_csv(path, fields, rows)
    print("Saved:", path, "rows:", len(rows))

print("\nVALIDATION PASSED")
print("Scenes:", len(timing))
print("Tracks:", len(eligible))
print("Method runs:", len(summary))
print("Frame results:", len(frames))