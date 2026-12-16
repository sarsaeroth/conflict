"""Climate step 02: rain and temperature over each country's rain-fed cereals while they grow, one row per country and year.

Weather: CRU TS 4.10, monthly, half-degree cells. Where crops are: GAEZ+ 2015 harvested area of six cereals, a fixed map, so that
farmers moving in response to weather cannot enter the measure. When they grow: GGCMI rain-fed planting and maturity days.
A season belongs to the year of its harvest, so months before New Year count towards the next year.
Borders are today's, for all years. `stations_*` is the share of the weight in cells with a weather station in reach: CRU fills the
rest with the long-run average, which hides a drought instead of showing one.
"""
from __future__ import annotations

import gzip
import shutil
import tempfile
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
import rasterio.transform
import shapefile

HERE = Path(__file__).resolve().parents[1]
RAW, OUT = HERE / "data" / "raw", HERE / "data" / "processed"
FIRST, LAST = 1950, 2025  # 1950 only feeds seasons harvested in 1951
CROPS = {"Barley": "bar", "Maize": "mai", "Millet": "mil", "Rice": "ri1", "Sorghum": "sor", "Wheat": "wheat"}
ROWS, COLS, FINE = 360, 720, 6  # half-degree grid, and five-minute cells to a side of one
MONTH_END = np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
MONTH_START = np.r_[0, MONTH_END[:-1]]


def countries() -> tuple[list[str], np.ndarray]:
    """Country number (1 on, 0 = none) of every five-minute cell, north to south."""
    r = shapefile.Reader(str(RAW / "borders" / "ne_50m_admin_0_countries.zip"))
    code = lambda rec: "XKX" if rec["ADM0_A3"] == "KOS" else (rec["ISO_A3_EH"] if rec["ISO_A3_EH"] != "-99" else rec["ADM0_A3"])
    pairs = sorted(((code(sr.record), sr.shape.__geo_interface__) for sr in r.iterShapeRecords()), key=lambda p: p[0])
    names = sorted({c for c, _ in pairs})
    number = {c: i + 1 for i, c in enumerate(names)}
    grid = rasterio.features.rasterize(((g, number[c]) for c, g in pairs), out_shape=(ROWS * FINE, COLS * FINE),
                                       transform=rasterio.transform.from_origin(-180, 90, 1 / 12, 1 / 12), fill=0, dtype="int32")
    return names, grid


def area(name: str) -> np.ndarray:
    with rasterio.open(RAW / "gaez" / name) as src:
        assert (src.height, src.width) == (ROWS * FINE, COLS * FINE) and abs(src.bounds.top - 90) < 1e-6, name
        a = src.read(1, masked=True).astype("float64").filled(0)
    return np.where(np.isfinite(a) & (a > 0), a, 0)


def monthly(var: str) -> tuple[np.ndarray, np.ndarray]:
    """Monthly values [month, row north to south, col] and whether a station was in reach."""
    with tempfile.TemporaryDirectory(dir=RAW / "cru") as tmp:
        plain = Path(tmp) / "x.nc"
        with gzip.open(RAW / "cru" / f"cru_ts4.10.1901.2025.{var}.dat.nc.gz") as f, plain.open("wb") as g:
            shutil.copyfileobj(f, g, 1 << 22)
        with netCDF4.Dataset(plain) as d:
            lat = d["lat"][:]
            assert lat[0] < lat[-1] and d["lon"][0] < -179
            a, n = (FIRST - 1901) * 12, (LAST - FIRST + 1) * 12
            assert len(d["time"]) == (2025 - 1901 + 1) * 12
            v = np.ma.filled(d[var][a:a + n].astype("float32"), np.nan)[:, ::-1]
            s = np.ma.filled(d["stn"][a:a + n], 0)[:, ::-1] > 0
    return v, s


def calendar(crop: str, coldest: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Planting and maturity day. Wheat is winter wheat where the coldest month averages -10 to 7 C, spring wheat elsewhere."""
    def read(c: str) -> tuple[np.ndarray, np.ndarray]:
        with netCDF4.Dataset(RAW / "calendar" / f"{c}_rf.nc4") as d:
            assert d["lat"][0] > d["lat"][-1] and d["planting_day"].shape == (ROWS, COLS)
            return tuple(np.ma.filled(d[k][:].astype("float64"), np.nan) for k in ("planting_day", "maturity_day"))
    if crop != "wheat":
        return read(crop)
    winter, (p1, m1), (p2, m2) = (coldest >= -10) & (coldest <= 7), read("wwh"), read("swh")
    return np.where(winter, p1, p2), np.where(winter, m1, m2)


def season(plant: np.ndarray, mature: np.ndarray) -> np.ndarray:
    """Share of each month inside the season [24 months: last year's twelve, then harvest year's; cell]."""
    start = np.where(plant <= mature, plant + 365, plant) - 1  # day count from 1 January of the year before harvest
    end = mature + 365
    days = np.zeros((24, len(plant)))
    for m in range(24):
        lo, hi = MONTH_START[m % 12] + 365 * (m // 12), MONTH_END[m % 12] + 365 * (m // 12)
        days[m] = np.clip(np.minimum(end, hi) - np.maximum(start, lo), 0, None) / (hi - lo)
    return days


def main() -> None:
    names, grid = countries()
    fine_to_cell = (np.arange(ROWS * FINE)[:, None] // FINE) * COLS + np.arange(COLS * FINE)[None, :] // FINE
    size = (len(names) + 1) * ROWS * COLS
    by = lambda a: np.bincount((grid.astype("int64") * ROWS * COLS + fine_to_cell).ravel(), a.ravel(), size).reshape(len(names) + 1, -1)[1:]
    land = by(np.repeat(np.cos(np.deg2rad(90 - (np.arange(ROWS * FINE) + 0.5) / 12))[:, None], COLS * FINE, 1))

    rain, rain_st = monthly("pre")
    temp, temp_st = monthly("tmp")
    flat = lambda a: a.reshape(len(a), -1)
    rain, rain_st, temp, temp_st = map(flat, (rain, rain_st, temp, temp_st))
    has = np.isfinite(rain[0]) & np.isfinite(temp[0])
    coldest = np.full(has.shape, np.nan)
    coldest[has] = temp[:, has].reshape(-1, 12, has.sum()).mean(0).min(0)
    month_days = np.tile(np.diff(np.r_[0, MONTH_END]), 2).astype(float)

    years = np.arange(FIRST + 1, LAST + 1)
    n = len(names)
    total = {k: np.zeros((n, len(years))) for k in ("rain", "temp", "stations_rain", "stations_temp")}
    weight, rainfed, harvested = np.zeros(n), np.zeros(n), np.zeros(n)
    for crop, short in CROPS.items():
        fed, whole = by(area(f"{crop}_Rainfed.tif")), by(area(f"{crop}_Total.tif"))
        rainfed += fed.sum(1)
        harvested += whole.sum(1)
        plant, mature = (a.ravel() for a in calendar(short, coldest.reshape(ROWS, COLS)))
        use = has & np.isfinite(plant) & np.isfinite(mature) & (fed.sum(0) > 0)
        w, share = fed[:, use], season(plant[use], mature[use])
        weight += w.sum(1)
        days = share * month_days[:, None]
        for i, y in enumerate(years):
            span = slice((y - 1 - FIRST) * 12, (y - 1 - FIRST) * 12 + 24)
            total["rain"][:, i] += w @ (rain[span][:, use] * share).sum(0)
            for k, a in (("temp", temp), ("stations_rain", rain_st), ("stations_temp", temp_st)):
                total[k][:, i] += w @ ((a[span][:, use] * days).sum(0) / days.sum(0))
        print(f"{crop}: {use.sum():,} cells; {fed[:, use].sum() / max(fed.sum(), 1e-9):.1%} of the rain-fed area has weather and a calendar", flush=True)

    with np.errstate(invalid="ignore", divide="ignore"):
        crops = {k + "_crop" if "stations" not in k else k: v / weight[:, None] for k, v in total.items()}
    lw = land * has
    rows = {}
    for k, (a, fn) in {"rain_land": (rain, np.sum), "temp_land": (temp, np.mean)}.items():
        v = np.stack([fn(a[(y - FIRST) * 12:(y - FIRST) * 12 + 12][:, has], axis=0) for y in years])
        with np.errstate(invalid="ignore", divide="ignore"):
            rows[k] = (lw[:, has] @ v.T.astype("float64")) / lw.sum(1)[:, None]
    d = pd.DataFrame({"iso3": np.repeat(names, len(years)), "year": np.tile(years, n)})
    for k, v in {**crops, **rows}.items():
        d[k] = v.ravel().round(4)
    with np.errstate(invalid="ignore", divide="ignore"):
        d["cereal_area"] = np.repeat(harvested, len(years)).round(3)
        d["irrigated_share"] = np.repeat(1 - rainfed / harvested, len(years)).round(4)
    d = d.dropna(subset=["rain_land"])
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "weather.csv", index=False)
    print(f"{d.iso3.nunique()} countries, {d.dropna(subset=['rain_crop']).iso3.nunique()} with rain-fed cereals, {years[0]}-{years[-1]}")


if __name__ == "__main__":
    main()
