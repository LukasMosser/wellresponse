"""Screen the Equinor Volve workbook for daily pressure prediction experiments."""

import argparse
from hashlib import sha256
from pathlib import Path

import pandas as pd

SHA256 = "514d4e38763e09be7fbad12313429909b9799b1a6ec999bf5f36e0df1b6c9cae"
OUT = Path(__file__).resolve().parent
START, CUT, END = map(pd.Timestamp, ("2015-01-01", "2016-01-03", "2016-04-05"))
DAY = pd.Timedelta(days=1)
COLUMNS = {
    "NPD_WELL_BORE_NAME": "well", "DATEPRD": "date", "WELL_TYPE": "role",
    "FLOW_KIND": "kind", "ON_STREAM_HRS": "hours", "AVG_DOWNHOLE_PRESSURE": "pressure",
    "BORE_OIL_VOL": "oil", "BORE_WAT_VOL": "water", "BORE_WI_VOL": "injection",
}


def load(path):
    if sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Workbook differs from the Equinor release. See README.md.")
    df = pd.read_excel(path, sheet_name="Daily Production Data", usecols=list(COLUMNS))
    df = df.rename(columns=COLUMNS).sort_values(["well", "date"])
    df["date"] = pd.to_datetime(df.date)
    if df[["well", "date"]].isna().any().any() or df.duplicated(["well", "date"]).any():
        raise ValueError("Missing or duplicate well/date keys")
    df["liquid"] = df.oil + df.water
    df["volume"] = df.liquid.where(df.kind == "production", df.injection)
    df["screen"] = df.pressure.between(100, 400)
    df["split"] = "outside"
    df.loc[df.date.between(START, CUT), "split"] = "train"
    df.loc[df.date.between(CUT + DAY, END), "split"] = "test"
    return df


def windows(df):
    # Group after filtering and break whenever a calendar date is absent.
    off = (df.kind == "production") & (df.role == "OP") & (df.hours == 0)
    off &= (df.oil == 0) & (df.water == 0) & df.screen
    for well, rows in df.groupby("well"):
        liquid = rows.set_index("date").liquid
        candidates = rows.loc[off.loc[rows.index]]
        for _, g in candidates.groupby(candidates.date.diff().ne(DAY).cumsum()):
            if len(g) < 4:
                continue
            first, last = g.date.iloc[0], g.date.iloc[-1]
            pressure = g.pressure
            jumps = pressure.diff()
            peak = jumps.abs().idxmax()
            before = liquid.get(first - DAY, float("nan"))
            after = liquid.get(last + DAY, float("nan"))
            repeats = pressure.duplicated().sum()
            flags = []
            if repeats:
                flags.append("repeated_pressure")
            if abs(jumps.loc[peak]) > 50:
                flags.append("jump_over_50_bar")
            if pressure.iloc[-1] < pressure.iloc[0]:
                flags.append("net_decline")
            if not (before > 0 and after > 0):
                flags.append("unbracketed")
            yield dict(
                well=well, start=first, end=last, days=len(g),
                split=g.split.iloc[0] if g.split.nunique() == 1 else "mixed",
                start_bar=pressure.iloc[0], end_bar=pressure.iloc[-1],
                repeated_values=repeats, consecutive_repeats=pressure.diff().eq(0).sum(),
                largest_step_bar=jumps.loc[peak], step_date=g.loc[peak, "date"],
                flags="|".join(flags),
            )


def coverage(df):
    for well, g in df[df.split != "outside"].groupby("well"):
        if not g.date.reset_index(drop=True).equals(pd.Series(pd.date_range(START, END))):
            raise ValueError(f"Incomplete daily coverage for {well}")
        if g.role.nunique() != 1 or g.kind.nunique() != 1:
            raise ValueError(f"Role change within the joint interval for {well}")
        counts = {}
        for split in ("train", "test"):
            part = g[g.split == split]
            counts[split + "_volume_days"] = part.volume.notna().sum()
            counts[split + "_pressure_days"] = part.screen.sum()
        for year in (2015, 2016):
            q = g[(g.date.dt.year == year) & (g.date.dt.quarter == 1)]
            total = q.liquid.sum(min_count=1)
            counts[f"water_cut_{year}Q1_pct"] = 100 * q.water.sum() / total if total > 0 else None
        yield dict(
            well=well, role=g.role.iloc[0], days=len(g), **counts,
            missing_pressure=g.pressure.isna().sum(), zero_pressure=g.pressure.eq(0).sum(),
            repeated_screened_pressure=g.pressure[g.screen].duplicated().sum(),
            zero_hours_positive_volume=((g.hours == 0) & (g.volume > 0)).sum(),
            positive_hours_zero_volume=((g.hours > 0) & (g.volume == 0)).sum(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    df = load(parser.parse_args().workbook)
    for filename, records in [("shutdown_windows.csv", windows(df)), ("coverage.csv", coverage(df))]:
        table = pd.DataFrame(records)
        table.to_csv(OUT / filename, index=False, float_format="%.5f", date_format="%Y-%m-%d")
        print(f"{filename}  {len(table)} rows")
