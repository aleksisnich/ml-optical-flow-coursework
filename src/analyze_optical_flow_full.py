import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

SOURCE = Path(
    "results/batch_benchmark/"
    "optical_flow_results_final/full_summary.csv"
)
OUTPUT = Path(
    "results/batch_benchmark/"
    "optical_flow_results_final/analysis"
)
OUTPUT.mkdir(parents=True, exist_ok=True)

METHODS = [
    "lk",
    "lk_ransac",
    "farneback",
    "farneback_center",
]

NAMES = {
    "lk": "Lucas-Kanade",
    "lk_ransac": "LK + RANSAC",
    "farneback": "Farneback half",
    "farneback_center": "Farneback center half",
}

def load_data():
    with SOURCE.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    for r in rows:
        for field in (
            "frames",
            "mean_iou",
            "success_05",
            "center_error_valid_px",
            "lost_frames",
            "mean_processing_ms",
            "processing_fps",
        ):
            r[field] = float(r[field])

    return rows

def save_csv(filename, rows):
    if not rows:
        return
    path = OUTPUT / filename
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Saved:", path)

def summarize(rows, group_name):
    result = []
    for method in METHODS:
        selected = [r for r in rows if r["method"] == method]

        if not selected:
            continue

        total_frames = sum(r["frames"] for r in selected)

        result.append({
            "group": group_name,
            "method": method,
            "tracks": len(selected),
            "frames": int(total_frames),
            "mean_iou": round(
                st.mean(r["mean_iou"] for r in selected), 5
            ),
            "median_iou": round(
                st.median(r["mean_iou"] for r in selected), 5
            ),
            "weighted_iou": round(
                sum(r["mean_iou"] * r["frames"] for r in selected)
                / total_frames, 5
            ),
            "mean_success_05": round(
                st.mean(r["success_05"] for r in selected), 5
            ),
            "weighted_success_05": round(
                sum(r["success_05"] * r["frames"] for r in selected)
                / total_frames, 5
            ),
            "mean_center_error_valid_px": round(
                st.mean(
                    r["center_error_valid_px"] for r in selected
                ), 3
            ),
            "lost_frames": int(
                sum(r["lost_frames"] for r in selected)
            ),
        })
    return result

def track_key(r):
    return (
        r["sequence"],
        r["target_id"],
        r["class_id"],
        r["run_id"],
    )

def paired_comparison(rows):
    by_track = defaultdict(dict)

    for r in rows:
        by_track[track_key(r)][r["method"]] = r

    if len(by_track) != 388:
        raise RuntimeError(
            f"Ожидалось 388 траекторий, найдено {len(by_track)}"
        )

    pairs = []
    base_method = "lk"

    for candidate in METHODS:
        if candidate == base_method:
            continue

        differences = []
        wins = ties = losses = 0

        for track in by_track.values():
            if set(track) != set(METHODS):
                raise RuntimeError("Неполный набор методов")

            a = track[base_method]["mean_iou"]
            b = track[candidate]["mean_iou"]
            delta = b - a
            differences.append(delta)

            if delta > 1e-6:
                wins += 1
            elif delta < -1e-6:
                losses += 1
            else:
                ties += 1

        pairs.append({
            "baseline": base_method,
            "candidate": candidate,
            "tracks": len(differences),
            "mean_delta_iou": round(st.mean(differences), 5),
            "median_delta_iou": round(st.median(differences), 5),
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "win_rate": round(
                wins / len(differences), 5
            ),
        })

    # Выбираем лучший метод по среднему IoU
    # отдельно для каждой траектории.
    best_counts = defaultdict(int)

    for track in by_track.values():
        best_score = max(
            track[m]["mean_iou"] for m in METHODS
        )
        best_methods = [
            m for m in METHODS
            if abs(track[m]["mean_iou"] - best_score) <= 1e-6
        ]

        if len(best_methods) == 1:
            best_counts[best_methods[0]] += 1
        else:
            best_counts["tie"] += 1

    best_rows = [
        {"method": m, "best_track_count": best_counts[m]}
        for m in METHODS + ["tie"]
    ]

    return pairs, best_rows, by_track

def print_results(rows, title):
    print("\n" + "=" * 92)
    print(title)
    print("=" * 92)
    print(
        f"{'Method':25s} {'Tracks':>6s} "
        f"{'Mean IoU':>10s} {'Median':>10s} "
        f"{'Success':>10s} {'Lost':>10s}"
    )

    for r in rows:
        print(
            f"{NAMES[r['method']]:25s} "
            f"{r['tracks']:6d} "
            f"{r['mean_iou']:10.4f} "
            f"{r['median_iou']:10.4f} "
            f"{r['mean_success_05']:10.4f} "
            f"{r['lost_frames']:10d}"
        )

def main():
    data = load_data()

    if len(data) != 1552:
        raise RuntimeError(
            f"Ожидалось 1552 строк, найдено {len(data)}"
        )

    overall = summarize(data, "all")
    print_results(overall, "ALL TRACKS: 388")

    categories = sorted(set(r["category"] for r in data))
    category_rows = []

    for category in categories:
        selected = [r for r in data if r["category"] == category]
        result = summarize(selected, category)
        category_rows.extend(result)
        print_results(result, f"CATEGORY: {category}")

    pairs, best, by_track = paired_comparison(data)

    print("\n" + "=" * 92)
    print("PAIRED COMPARISON AGAINST LUCAS-KANADE")
    print("=" * 92)

    for r in pairs:
        print(
            f"{NAMES[r['candidate']]:25s} "
            f"delta IoU={r['mean_delta_iou']:+.4f} "
            f"wins={r['wins']} "
            f"losses={r['losses']} "
            f"ties={r['ties']}"
        )

    print("\nBEST METHOD PER TRACK")
    for r in best:
        print(
            f"{NAMES.get(r['method'], r['method']):25s} "
            f"{r['best_track_count']}"
        )

    # Кандидаты для видеодемонстрации:
    # траектории, где RANSAC заметно лучше LK.
    examples = []

    for key, track in by_track.items():
        delta = (
            track["lk_ransac"]["mean_iou"]
            - track["lk"]["mean_iou"]
        )

        examples.append({
            "sequence": key[0],
            "target_id": key[1],
            "class_id": key[2],
            "run_id": key[3],
            "category": track["lk"]["category"],
            "frames": int(track["lk"]["frames"]),
            "lk_iou": round(track["lk"]["mean_iou"], 5),
            "ransac_iou": round(
                track["lk_ransac"]["mean_iou"], 5
            ),
            "delta_iou": round(delta, 5),
        })

    examples.sort(
        key=lambda r: r["delta_iou"],
        reverse=True
    )

    save_csv("overall_metrics.csv", overall)
    save_csv("category_metrics.csv", category_rows)
    save_csv("paired_comparison.csv", pairs)
    save_csv("best_method_counts.csv", best)
    save_csv("ransac_vs_lk_examples.csv", examples)

    print("\nTOP 10 RANSAC IMPROVEMENTS")
    for r in examples[:10]:
        print(
            f"{r['sequence']} ID={r['target_id']} "
            f"class={r['category']} "
            f"LK={r['lk_iou']:.3f} "
            f"RANSAC={r['ransac_iou']:.3f} "
            f"delta={r['delta_iou']:+.3f}"
        )

    print("\nANALYSIS COMPLETE")

if __name__ == "__main__":
    main()