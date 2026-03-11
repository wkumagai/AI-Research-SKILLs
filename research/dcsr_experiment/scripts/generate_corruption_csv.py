"""Generate results_tables/corruption.csv from EXP-3 JSON results.

Reads corruption_results.json for each method and produces a CSV with
accuracy values as percentages (2 decimal places).
"""

import csv
import json
from pathlib import Path

RESULT_ROOT = Path(
    "/Users/kumacmini/AI-Research-SKILLs/research/dcsr_experiment"
    "/results/exp3_corruption/vit_tiny"
)
OUT_DIR = Path(
    "/Users/kumacmini/AI-Research-SKILLs/research/dcsr_experiment/results_tables"
)

METHODS = [
    ("baseline", "Baseline"),
    ("decov", "DeCov"),
    ("vcreg", "VCReg"),
    ("dcsr_v2", "DCSR_v2"),
]

SEVERITY_KEYS = ["1", "2", "3", "4", "5"]


def to_pct(value: float) -> str:
    """Convert a 0-1 fraction to a percentage string with 2 decimal places."""
    return f"{value * 100:.2f}"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "corruption.csv"

    fieldnames = [
        "method",
        "clean_acc",
        "corrupt_avg_acc",
        "corruption_drop",
        "relative_drop",
        "sev_1",
        "sev_2",
        "sev_3",
        "sev_4",
        "sev_5",
    ]

    rows = []
    for dirname, label in METHODS:
        json_path = RESULT_ROOT / dirname / "seed_0" / "corruption_results.json"
        if not json_path.exists():
            print(f"  [SKIP] {json_path} not found")
            continue

        with open(json_path) as f:
            data = json.load(f)

        per_sev = data.get("per_severity_mean", {})

        row = {
            "method": label,
            "clean_acc": to_pct(data["clean_acc"]),
            "corrupt_avg_acc": to_pct(data["overall_corrupt_acc"]),
            "corruption_drop": to_pct(data["corruption_drop"]),
            "relative_drop": to_pct(data["relative_corruption_drop"]),
        }
        for key in SEVERITY_KEYS:
            row[f"sev_{key}"] = to_pct(per_sev[key])

        rows.append(row)

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
