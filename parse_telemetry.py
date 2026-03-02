"""Parse COSMOS telemetry .xlsx exports into per-packet DataFrames."""

from pathlib import Path
import warnings
import pandas as pd

warnings.filterwarnings("ignore", message=".*Downcasting.*", category=FutureWarning)

REPEATED_COLS = [
    "PACKET_TIMESECONDS", "PACKET_TIMEFORMATTED",
    "RECEIVED_TIMESECONDS", "RECEIVED_TIMEFORMATTED", "RECEIVED_COUNT",
    "CCSDS_VERSION", "CCSDS_TYPE", "CCSDS_SECONDARY_HEADER_FLAG",
    "CCSDS_APID", "CCSDS_SEQUENCE_FLAG", "CCSDS_SEQUENCE_COUNT",
    "CCSDS_PACKET_DATA_LENGTH", "CCSDS_TIMESTAMP_PREAMBLE",
    "CCSDS_YEAR", "CCSDS_MONTH", "CCSDS_DAY_OF_MONTH",
    "CCSDS_HOURS", "CCSDS_MINUTES", "CCSDS_SECONDS",
    "CCSDS_VERSION_NUMBER_MAJOR", "CCSDS_VERSION_NUMBER_MINOR",
    "CCSDS_VERSION_NUMBER_PATCH", "CCSDS_PACKET_ID",
]


def _dedupe_columns(header):
    seen, out = {}, []
    for name in header:
        if name not in seen:
            seen[name] = 0
            out.append(name)
        else:
            seen[name] += 1
            out.append(f"{name}__{seen[name]}")
    return out


def _coalesce(df, prefix):
    cols = [c for c in df.columns if c == prefix or c.startswith(prefix + "__")]
    if len(cols) <= 1:
        return df
    combined = df[cols].astype(object)
    df[prefix] = combined.bfill(axis=1).iloc[:, 0]
    return df.drop(columns=[c for c in cols if c != prefix])


def _to_numeric(df):
    for col in df.select_dtypes("object").columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        if df[col].notna().sum() > 0 and converted.notna().sum() / df[col].notna().sum() >= 0.95:
            df[col] = converted
    return df


def load_telemetry(path, header_row=2):
    raw = pd.read_excel(path, sheet_name=0, header=None)
    header = raw.iloc[header_row].astype(str).tolist()
    data = raw.iloc[header_row + 1:].reset_index(drop=True)
    data.columns = _dedupe_columns(header)

    for col in REPEATED_COLS:
        data = _coalesce(data, col)

    data = data.dropna(how="all").reset_index(drop=True)

    if "PACKET_TIMEFORMATTED" in data.columns:
        data["time"] = pd.to_datetime(data["PACKET_TIMEFORMATTED"], errors="coerce")

    packets = {}
    for name, grp in data.groupby("PACKET"):
        df = grp.dropna(axis=1, how="all").reset_index(drop=True)
        packets[str(name)] = _to_numeric(df)
    return packets


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "telemetry/"
    files = list(Path(path).glob("*.xlsx")) if Path(path).is_dir() else [Path(path)]

    for f in files:
        print(f"\n{'='*60}\n{f.name}\n{'='*60}")
        pkts = load_telemetry(f)
        for name, df in sorted(pkts.items()):
            print(f"  {name}: {len(df)} rows, {len(df.columns)} cols")
