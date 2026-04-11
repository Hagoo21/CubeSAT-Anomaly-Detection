"""
Build the cubesat_anomaly_detection_dataset folder.
One subfolder per scenario with raw_telemetry.csv, parsed_telemetry/,
commands.csv (if available), and README.md.
"""

import os
import glob
import openpyxl
import csv
import pandas as pd

from parse_telemetry import load_telemetry

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "cubesat_anomaly_detection_dataset")

BASELINE_TLM = os.path.join(DATA, "telemetry", "baseline")
ANOMALOUS_TLM = os.path.join(DATA, "telemetry", "anomalous")
COMMANDS = os.path.join(DATA, "commands")

ENVIRONMENT_BLOCK = """\
## Environment Setup

- **Turntable stabilization**: 3 weights on the turntable for stability
- **Magnets**: 10 cm away from the CubeSat
- **Sun lamp**: 30 cm away from the CubeSat
- **Lighting**: No natural lighting
"""

# Column prefixes to exclude from parsed signal files
SKIP_PREFIXES = (
    "CCSDS_", "PACKET_TIME", "RECEIVED_TIME", "RECEIVED_COUNT",
)
SKIP_EXACT = {"TARGET", "PACKET"}


def is_signal_column(col_name):
    """Return True if this column is a telemetry signal (not metadata)."""
    if col_name in SKIP_EXACT:
        return False
    for prefix in SKIP_PREFIXES:
        if col_name.startswith(prefix):
            return False
    return True


def xlsx_to_csv(xlsx_path, csv_path):
    """Convert first sheet of an xlsx file to csv."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb.active
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for row in ws.iter_rows(values_only=True):
            writer.writerow(row)
    wb.close()


def parse_telemetry_to_signals(xlsx_path, out_dir):
    """Parse an xlsx telemetry file into per-signal CSVs in out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    packets = load_telemetry(xlsx_path)
    count = 0
    for packet_name, df in packets.items():
        if "PACKET_TIMEFORMATTED" not in df.columns:
            continue
        signal_cols = [c for c in df.columns if is_signal_column(c)]
        for col in signal_cols:
            mask = df[col].notna()
            if mask.sum() == 0:
                continue
            subset = df.loc[mask, ["PACKET_TIMEFORMATTED", col]].copy()
            subset.columns = ["timestamp", "value"]
            subset.to_csv(os.path.join(out_dir, f"{col}.csv"), index=False)
            count += 1
    return count


def scenario_name_from_tlm(filename):
    """Extract scenario name from a telemetry filename like 'foo_tlm.xlsx'."""
    return filename.replace("_tlm.xlsx", "")


def find_cmd_file(scenario_name):
    """Find matching command xlsx for a scenario."""
    cmd_path = os.path.join(COMMANDS, f"{scenario_name}_cmd.xlsx")
    if os.path.exists(cmd_path):
        return cmd_path
    return None


def classify(scenario_name, source_dir):
    """Return 'baseline' or 'anomalous' based on source directory."""
    if "baseline" in source_dir:
        return "baseline"
    return "anomalous"


def make_readme(scenario_name, category, has_commands):
    lines = []
    title = scenario_name.replace("_", " ").replace("-", " ").title()
    lines.append(f"# {title}\n")
    lines.append(f"**Category**: {category}\n")

    lines.append("## Files\n")
    lines.append("- `raw_telemetry.csv` — Raw telemetry data recorded from COSMOS")
    lines.append("- `parsed_telemetry/` — One CSV per signal with columns: `timestamp`, `value`")
    if has_commands:
        lines.append("- `commands.csv` — Command log recorded from COSMOS")
    lines.append("")

    lines.append(ENVIRONMENT_BLOCK)
    return "\n".join(lines)


def main():
    os.makedirs(OUT, exist_ok=True)

    # Gather all telemetry xlsx files
    scenarios = []
    for tlm_dir in [BASELINE_TLM, ANOMALOUS_TLM]:
        for path in sorted(glob.glob(os.path.join(tlm_dir, "*_tlm.xlsx"))):
            fname = os.path.basename(path)
            name = scenario_name_from_tlm(fname)
            scenarios.append((name, path, tlm_dir))

    for name, tlm_path, tlm_dir in scenarios:
        category = classify(name, tlm_dir)
        folder = os.path.join(OUT, category, name)
        os.makedirs(folder, exist_ok=True)

        # Convert raw telemetry
        print(f"  {category}/{name}/raw_telemetry.csv")
        xlsx_to_csv(tlm_path, os.path.join(folder, "raw_telemetry.csv"))

        # Parse into per-signal CSVs
        parsed_dir = os.path.join(folder, "parsed_telemetry")
        print(f"  {category}/{name}/parsed_telemetry/ ...", end=" ")
        n = parse_telemetry_to_signals(tlm_path, parsed_dir)
        print(f"({n} signals)")

        # Convert commands if available
        cmd_path = find_cmd_file(name)
        has_commands = cmd_path is not None
        if has_commands:
            print(f"  {category}/{name}/commands.csv")
            xlsx_to_csv(cmd_path, os.path.join(folder, "commands.csv"))

        # Write README
        readme = make_readme(name, category, has_commands)
        with open(os.path.join(folder, "README.md"), "w", encoding="utf-8") as f:
            f.write(readme)

    print(f"\nDone — {len(scenarios)} scenarios written to {OUT}")


if __name__ == "__main__":
    main()
