import json
import csv
import statistics
from pathlib import Path
import matplotlib.pyplot as plt

folder = Path("results/pathmnist_alltest")
seeds = [11, 22, 33]
records = []

for seed in seeds:
    file = folder / f"run_{seed}.json"
    with file.open("r") as f:
        result = json.load(f)

    for model in ["random", "ssl"]:
        for item in result["models"][model]:
            records.append({
                "seed": seed,
                "model": model,
                "labels_per_class": item["labels_per_class"],
                "accuracy": item["accuracy"],
                "macro_f1": item["macro_f1"]
            })

summary = []

for model in ["random", "ssl"]:
    for budget in [2, 10, 30, 100]:
        rows = [
            r for r in records
            if r["model"] == model
            and r["labels_per_class"] == budget
        ]

        summary.append({
            "model": model,
            "labels_per_class": budget,
            "accuracy_mean": statistics.mean(r["accuracy"] for r in rows),
            "accuracy_std": statistics.stdev(r["accuracy"] for r in rows),
            "macro_f1_mean": statistics.mean(r["macro_f1"] for r in rows),
            "macro_f1_std": statistics.stdev(r["macro_f1"] for r in rows)
        })

csv_file = folder / "combined_summary.csv"

with csv_file.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)

print("\nCOMBINED RESULTS")
for row in summary:
    print(
        row["model"],
        "Labels:", row["labels_per_class"],
        "Accuracy:", round(row["accuracy_mean"] * 100, 2), "%",
        "+/-", round(row["accuracy_std"] * 100, 2),
        "Macro-F1:", round(row["macro_f1_mean"], 4)
    )

for metric, title, ylabel in [
    ("accuracy", "PathMNIST Classification Accuracy", "Accuracy (%)"),
    ("macro_f1", "PathMNIST Macro-F1 Score", "Macro-F1")
]:
    plt.figure(figsize=(8, 5))

    for model in ["random", "ssl"]:
        rows = [r for r in summary if r["model"] == model]
        x = [r["labels_per_class"] for r in rows]
        y = [r[f"{metric}_mean"] for r in rows]
        err = [r[f"{metric}_std"] for r in rows]

        if metric == "accuracy":
            y = [v * 100 for v in y]
            err = [v * 100 for v in err]

        plt.errorbar(
            x, y, yerr=err,
            marker="o", capsize=4, label=model.upper()
        )

    plt.title(title)
    plt.xlabel("Labeled Images per Class")
    plt.ylabel(ylabel)
    plt.xticks([2, 10, 30, 100])
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(folder / f"{metric}_comparison.png", dpi=300)
    plt.close()

print("\nFiles generated successfully:")
print(csv_file)
print(folder / "accuracy_comparison.png")
print(folder / "macro_f1_comparison.png")

