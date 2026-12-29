"""Extract median GEOID height per day — ONLY for specified dates
Output: date, geoid_median
"""

import glob
import os
import re

import geopandas as gpd
import numpy as np
import pandas as pd

# CONFIG
DATA_DIR = os.environ.get("THESIS_DATA_DIR", "data")

SHP_DIR = os.path.join(DATA_DIR, "psscenes_and_swot", "swot_PIXC", "pixc_shpfiles_extracted")
OUT_CSV = os.path.join(SHP_DIR, "daily_geoid_median_selected.csv")

GEOID_COL_CANDIDATES = ["geoid"]

FNAME_TS_RE = re.compile(r"(\d{8})T(\d{6})")

# the TARGET DATES
TARGET_DATES = """
20230801
20230811
20230822
20230830
20230901
20230912
20230920
20231003
20231011
20231012
20231023
20231101
20231102
20231113
20231122
20231123
20231204
20240115
20240125
20240205
20240215
20240508
20240519
20240528
20240529
20240609
20240617
20240619
20240630
20240708
20240710
20240721
20240731
20240810
20240819
20240820
20240831
20240909
20240910
20240921
20240930
20241001
20241012
20241021
20241022
20241102
20241112
20241123
20241201
20241203
20241214
20241222
20241224
20250113
20250202
20250223
20250316
20250405
20250418
20250426
20250428
20250509
20250517
20250519
20250530
20250607
20250609
20250619
20250628
20250629
20250710
20250719
20250720
20250731
20250809
20250821
20250830
20250911
20250919
20250921
20251002
20251010
20251012
20251023
20251031
20251102
20251113
20251121
20251122
20251203
20251212
20251213
20251224
20260102
20260103
20260123
20260124
20260204
20260212
20260214
20260225
20260305
20260307
20260318
20260326
20260328
20260408
20260416
20260417
20260428
20260507
20260519
20260528
20260529
20260609
20260619
20260630
20260709
20260710
20260721
20260729
20260731
""".split()

TARGET_DATES_SET = set(TARGET_DATES)
print(f"Target dates requested: {len(TARGET_DATES_SET)}")

# COLLECT SHAPEFILES
shp_files = sorted(glob.glob(os.path.join(SHP_DIR, "*.shp")))
print(f"Found {len(shp_files)} shapefiles total in folder")

if not shp_files:
    raise SystemExit(f"No .shp files found under {SHP_DIR}")

# PROCESS ONLY MATCHING FILES
rows = []
matched_dates_found = set()

for shp_path in shp_files:
    fname = os.path.basename(shp_path)

    m = FNAME_TS_RE.search(fname)
    if not m:
        continue
    date_str = m.group(1)
    full_ts = f"{m.group(1)}T{m.group(2)}"

    # skip anything not in the target list
    if date_str not in TARGET_DATES_SET:
        continue

    matched_dates_found.add(date_str)

    try:
        gdf = gpd.read_file(shp_path)
    except Exception as e:
        print(f"  Skipped (unreadable): {fname} -> {e}")
        continue

    geoid_col = None
    for cand in GEOID_COL_CANDIDATES:
        if cand in gdf.columns:
            geoid_col = cand
            break

    if geoid_col is None:
        print(f"  Skipped (no geoid-like column found): {fname}")
        print(f"    Available columns: {gdf.columns.tolist()}")
        continue

    geoid_vals = pd.to_numeric(gdf[geoid_col], errors="coerce").dropna().values
    n = len(geoid_vals)

    if n == 0:
        print(f"  Skipped (no valid geoid values): {fname}")
        continue

    rows.append(
        {
            "date": date_str,
            "timestamp": full_ts,
            "source_file": fname,
            "n_points": n,
            "geoid_median": round(float(np.median(geoid_vals)), 4),
        }
    )

# REPORT ANY TARGET DATES THAT HAD NO MATCHING FILE
missing_dates = TARGET_DATES_SET - matched_dates_found
if missing_dates:
    print(f"\nWARNING: {len(missing_dates)} target dates had no matching shapefile in the folder:")
    for d in sorted(missing_dates):
        print(f"  {d}")

# SAVE
result_df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
result_df_out = result_df[["date", "geoid_median"]]
result_df_out.to_csv(OUT_CSV, index=False)

result_df.to_csv(os.path.join(SHP_DIR, "daily_geoid_median_selected_full.csv"), index=False)

print(f"\nDone. Median geoid computed for {len(result_df)} / {len(TARGET_DATES_SET)} target dates.")
print(f"Saved -> {OUT_CSV}")
print(result_df_out)
