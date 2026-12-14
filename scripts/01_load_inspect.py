"""Load DCID v2.0 and v1.5, report basic shape/severity/dyad stats, and write a
normalized parquet for downstream pair-extraction. Cyber-only — no MID merge."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)


def load_v2() -> pd.DataFrame:
    df = pd.read_csv(RAW / "dcid_2.0.tab", sep="\t")
    df.columns = [c.strip() for c in df.columns]
    return df


def load_v15() -> pd.DataFrame:
    df = pd.read_excel(RAW / "dcid_1.5.xlsx")
    df.columns = [c.strip() for c in df.columns]
    return df


def parse_dates(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_datetime(df[col], errors="coerce")


def normalize_v2(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out["incident_id"] = df["Cyberincidentnum"]
    out["dyad"] = df["Dyadpair"].astype(str)
    out["state_a"] = df["StateA"].str.strip('"').str.strip()
    out["state_b"] = df["StateB"].str.strip('"').str.strip()
    out["name"] = df["Name"].astype(str).str.strip('"').str.strip()
    out["start"] = parse_dates(df, "interactionstartdate")
    out["end"] = parse_dates(df, "interactionenddate")
    out["method"] = pd.to_numeric(df["method"], errors="coerce")
    out["target_type"] = pd.to_numeric(df["targettype"], errors="coerce")
    out["initiator_cow"] = pd.to_numeric(df["initiator"], errors="coerce")
    out["cyber_objective"] = pd.to_numeric(df["cyber_objective"], errors="coerce")
    out["severity"] = pd.to_numeric(df["severity"], errors="coerce")
    out["objective_achieved"] = pd.to_numeric(df["objective_achievement"], errors="coerce")
    out["concession"] = pd.to_numeric(df["Concession"], errors="coerce")
    out["info_op"] = pd.to_numeric(df["information_operation"], errors="coerce")
    out["third_party"] = pd.to_numeric(df["3rdpartyinitiator"], errors="coerce")
    out["ransomware"] = pd.to_numeric(df["Ransomware"], errors="coerce")
    out["supply_chain"] = pd.to_numeric(df["Supply Ch"], errors="coerce")
    out["crit_inf"] = pd.to_numeric(df["Crit Inf"], errors="coerce")

    # Initiator's COW code identifies which side started; tag whether it matches
    # StateA or StateB. We don't have COW codes in StateA/B columns directly
    # (those are name strings), so derive initiator_side from a small COW map.
    out["initiator_side"] = "unknown"  # populated below using a lookup
    return out


COW_TO_NAME = {
    # Minimal COW→name map for the states present in DCID. Extend if needed.
    2: "US", 20: "Canada", 70: "Mexico", 200: "UK", 210: "Netherlands",
    220: "France", 255: "Germany", 290: "Poland", 305: "Austria",
    325: "Italy", 343: "Macedonia", 344: "Croatia", 345: "Yugoslavia",
    349: "Slovenia", 350: "Greece", 360: "Romania", 365: "Russia",
    366: "Estonia", 367: "Latvia", 368: "Lithuania", 369: "Ukraine",
    370: "Belarus", 372: "Georgia", 375: "Finland", 380: "Sweden",
    385: "Norway", 390: "Denmark", 432: "Mali", 437: "Cote dIvoire",
    475: "Nigeria", 500: "Uganda", 501: "Kenya", 510: "Tanzania",
    517: "Rwanda", 520: "Somalia", 530: "Ethiopia", 540: "Angola",
    551: "Zambia", 552: "Zimbabwe", 553: "Malawi", 560: "South Africa",
    616: "Tunisia", 620: "Libya", 625: "Sudan", 630: "Iran",
    640: "Turkey", 645: "Iraq", 651: "Egypt", 652: "Syria",
    660: "Lebanon", 663: "Jordan", 666: "Israel", 670: "Saudi Arabia",
    679: "Yemen", 690: "Kuwait", 692: "Bahrain", 694: "Qatar",
    696: "UAE", 698: "Oman", 700: "Afghanistan", 701: "Turkmenistan",
    702: "Tajikistan", 703: "Kyrgyzstan", 704: "Uzbekistan", 705: "Kazakhstan",
    710: "China", 712: "Mongolia", 713: "Taiwan", 731: "N Korea",
    732: "S Korea", 740: "Japan", 750: "India", 770: "Pakistan",
    771: "Bangladesh", 775: "Myanmar", 780: "Sri Lanka", 790: "Nepal",
    800: "Thailand", 811: "Cambodia", 812: "Laos", 816: "Vietnam",
    820: "Malaysia", 830: "Singapore", 840: "Philippines", 850: "Indonesia",
    900: "Australia", 920: "New Zealand",
}


def tag_initiator_side(df: pd.DataFrame) -> pd.DataFrame:
    name_for = df["initiator_cow"].map(COW_TO_NAME)
    same_a = name_for.eq(df["state_a"])
    same_b = name_for.eq(df["state_b"])
    df["initiator_side"] = "unknown"
    df.loc[same_a, "initiator_side"] = "A"
    df.loc[same_b, "initiator_side"] = "B"
    return df


def report(df: pd.DataFrame, label: str) -> None:
    print(f"\n=== {label} ===")
    print(f"rows: {len(df)}  cols: {df.shape[1]}")
    print(f"date range: {df['start'].min()}  →  {df['start'].max()}")
    print(f"unique dyads: {df['dyad'].nunique()}")
    print("incidents per dyad (top 10):")
    print(df.groupby("dyad").size().sort_values(ascending=False).head(10).to_string())
    print("severity distribution:")
    print(df["severity"].value_counts().sort_index().to_string())
    print("initiator_side counts:")
    print(df["initiator_side"].value_counts(dropna=False).to_string())
    miss = df["initiator_cow"].notna() & df["initiator_side"].eq("unknown")
    if miss.any():
        print(f"\nWARN: {miss.sum()} incidents with initiator_cow but no COW→name match")
        print(df.loc[miss, ["initiator_cow", "state_a", "state_b"]].drop_duplicates().to_string())


def main() -> int:
    v2 = normalize_v2(load_v2())
    v2 = tag_initiator_side(v2)
    report(v2, "DCID v2.0")
    out_path = PROC / "dcid_v2_normalized.csv"
    v2.to_csv(out_path, index=False)
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
