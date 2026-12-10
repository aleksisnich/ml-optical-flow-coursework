import csv
import statistics
from pathlib import Path

base = Path("results/batch_benchmark")

files = {
    "fast (полное разрешение)": base / "optical_flow_results_fast/pilot_10_shared_flow_timing.csv",
    "half (половинное разрешение)": base / "optical_flow_results_half/pilot_10_shared_flow_timing.csv"
}

for name, path in files.items():
    print(f"\n{'=' * 60}")
    print(name)

    if not path.exists():
        print("Файл не найден:", path)
        continue

    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print("Нет данных")
        continue

    print("Количество записей:", len(rows))
    print("Столбцы:", list(rows[0].keys()))

    for column in rows[0]:
        values = []

        for row in rows:
            try:
                values.append(float(row[column]))
            except (ValueError, TypeError):
                pass

        if len(values) == len(rows) and values:
            print(
                f"{column:25s} "
                f"mean={statistics.mean(values):.3f} "
                f"median={statistics.median(values):.3f} "
                f"min={min(values):.3f} "
                f"max={max(values):.3f}"
            )