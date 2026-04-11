"""Use this script to automatically update the README.md for the cubesat_anomaly_detection_dataset."""

import os

DATASET_DIR = os.path.dirname(os.path.abspath(__file__))


def count_csv_lines(path):
    """Count data lines in a CSV (excludes header)."""
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f) - 1


def main():
    baseline_dir = os.path.join(DATASET_DIR, "baseline")
    anomalous_dir = os.path.join(DATASET_DIR, "anomalous")

    baseline_scenarios = sorted(os.listdir(baseline_dir)) if os.path.isdir(baseline_dir) else []
    anomalous_scenarios = sorted(os.listdir(anomalous_dir)) if os.path.isdir(anomalous_dir) else []

    total_lines = 0
    scenario_details = []

    for category, scenarios, cat_dir in [
        ("baseline", baseline_scenarios, baseline_dir),
        ("anomalous", anomalous_scenarios, anomalous_dir),
    ]:
        for name in scenarios:
            raw_path = os.path.join(cat_dir, name, "raw_telemetry.csv")
            if not os.path.exists(raw_path):
                continue
            lines = count_csv_lines(raw_path)
            total_lines += lines
            scenario_details.append((category, name, lines))

    readme = f"""# CubeSAT Anomaly Detection Dataset

## Summary

| Metric | Count |
|---|---|
| Total telemetry lines | {total_lines:,} |
| Baseline scenarios | {len(baseline_scenarios)} |
| Anomalous scenarios | {len(anomalous_scenarios)} |
| Total scenarios | {len(baseline_scenarios) + len(anomalous_scenarios)} |

## Scenarios

### Baseline ({len(baseline_scenarios)})

| Scenario | Telemetry Lines |
|---|---|
"""
    for cat, name, lines in scenario_details:
        if cat == "baseline":
            readme += f"| {name} | {lines:,} |\n"

    readme += f"""
### Anomalous ({len(anomalous_scenarios)})

| Scenario | Telemetry Lines |
|---|---|
"""
    for cat, name, lines in scenario_details:
        if cat == "anomalous":
            readme += f"| {name} | {lines:,} |\n"

    out_path = os.path.join(DATASET_DIR, "README.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(readme)
    print(f"Written to {out_path}")


if __name__ == "__main__":
    main()
