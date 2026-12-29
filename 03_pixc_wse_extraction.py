"""SWOT PIXC (.nc) -> Water Surface Elevation (WSE), direct pipeline
Goes straight from raw granules to a final master log — no
intermediate per-date shapefile step.

WHAT CHANGED FROM THE SHAPEFILE VERSION:
  1. classification filter is now [3,4,5,6] (protocol-correct),
     not [3,4] — pulled fresh from the .nc, nothing pre-dropped.
  2. The ±6 m WSE window (Step 7) is purely histogram-based on
     that date's own points — NOT staff-gauge dependent. It exists
     to strip misclassified land pixels (which scatter across the
     surrounding topography) from the real water surface (which is
     nearly flat). Kept as-is; toggle APPLY_WSE_WINDOW off only if
     you want to test without it.
  3. The bimodal cut (Step 10) now has guardrails so it can't
     collapse a date to 1-2 points on noise (see README block
     above each guardrail constant below). Every date where the
     bimodal check fires gets an automatic QC histogram PNG.
  4. No staff gauge, no shapefile output. Final deliverable is
     results_by_nc/master_log_wse.csv, plus optional per-date
     point CSVs and QC PNGs for anything flagged.
"""

import glob
import os
import re
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from scipy.signal import argrelextrema
from scipy.spatial import cKDTree
from scipy.stats import gaussian_kde
from tqdm import tqdm

warnings.filterwarnings("ignore", category=RuntimeWarning)

# 0. CONFIG

DATA_DIR = os.environ.get("THESIS_DATA_DIR", "data")

BASE_DIR = os.path.join(DATA_DIR, "psscenes_and_swot", "swot_PIXC", "zips")
REQUIRE_PASS_TILE = None  # AOI polygon decides relevance, not the filename —
# the reach is crossed by more than one pass/tile

# AOI polygon (fill this in — reused from the first extraction script)
AOI_SHP_PATH = os.path.join(DATA_DIR, "psscenes_and_swot", "aoi", "aoi_g2.shp")

# River centerline with chainage
CENTERLINE_PATH = os.path.join(DATA_DIR, "psscenes_and_swot", "aoi", "centreline.shp")
CHAINAGE_FIELD = "Chainage"

UTM_CRS = "EPSG:32645"
TRANSECT_CHAINAGE_MIN = 692
TRANSECT_CHAINAGE_MAX = 792
TRANSECT_NEAR_DIST_MAX = 60
CHAINAGE_JOIN_RADIUS = 200

# Step 6: quality filter
KEEP_CLASSIFICATION = [3, 4, 5, 6]
BRIGHT_LAND_FLAG_OK = 0
LAYOVER_IMPACT_MAX = 0.5

# Step 7: adaptive WSE window (histogram-based, NOT staff-gauge based)
APPLY_WSE_WINDOW = True
WSE_WINDOW_HALFWIDTH = 6

# Step 10: bimodal-cut guardrails (new — prevents collapse to 1-2 pts)
MIN_POINTS_FOR_BIMODAL_CHECK = 15  # below this, don't even attempt mode-splitting
MIN_MODE_SEPARATION = 2.0  # m; protocol describes artifact as +3-5 m step
MIN_FINAL_FRACTION = 0.30  # reject a cut that would keep < 30% of points

# Output
RESULTS_DIR = os.path.join(BASE_DIR, "results_by_nc")
os.makedirs(RESULTS_DIR, exist_ok=True)
SAVE_PER_DATE_POINTS = True  # per-date CSV of final points used (not shapefile)
AUTO_QC_PLOT_FLAGGED_DATES = True  # auto-save histogram PNG for any date the
# bimodal check fires on (applied OR rejected)

# 1. FILE DISCOVERY
nc_files = glob.glob(os.path.join(BASE_DIR, "**", "*.nc"), recursive=True)
if REQUIRE_PASS_TILE:
    nc_files = [f for f in nc_files if REQUIRE_PASS_TILE in os.path.basename(f)]
nc_files = sorted(set(nc_files))
print(f"Found {len(nc_files)} matching .nc granules under {BASE_DIR}")
if not nc_files:
    raise SystemExit("No matching .nc files found — check BASE_DIR / REQUIRE_PASS_TILE.")

FNAME_DATE_RE = re.compile(r"(\d{8})T(\d{6})")


def get_acquisition_datetime(nc_path):
    fname = os.path.basename(nc_path)
    m = FNAME_DATE_RE.search(fname)
    if m:
        return m.group(1), m.group(0)
    try:
        ds_root = xr.open_dataset(nc_path)
        ts_attr = ds_root.attrs.get("time_coverage_start", None)
        ds_root.close()
        if ts_attr:
            ts = pd.to_datetime(ts_attr)
            return ts.strftime("%Y%m%d"), ts.strftime("%Y%m%dT%H%M%S")
    except Exception:
        pass
    return "UNKNOWNDATE", "UNKNOWNTIME_" + fname.replace(".nc", "")


# 2. AOI, CENTERLINE
aoi_gdf = gpd.read_file(AOI_SHP_PATH)
if aoi_gdf.crs is None:
    raise SystemExit(f"AOI file has no CRS defined: {AOI_SHP_PATH}")
aoi_gdf_4326 = aoi_gdf.to_crs("EPSG:4326")
aoi_union_4326 = aoi_gdf_4326.geometry.union_all()
aoi_bounds = aoi_gdf_4326.total_bounds  # minx, miny, maxx, maxy

centerline_gdf = gpd.read_file(CENTERLINE_PATH)
if CHAINAGE_FIELD not in centerline_gdf.columns:
    raise SystemExit(
        f"Centerline file missing '{CHAINAGE_FIELD}' column. "
        f"Found: {list(centerline_gdf.columns)}"
    )
if centerline_gdf.crs is None:
    raise SystemExit(f"Centerline file has no CRS defined: {CENTERLINE_PATH}")
centerline_gdf = centerline_gdf.to_crs(UTM_CRS)
centerline_xy = np.column_stack(
    [centerline_gdf.geometry.x.values, centerline_gdf.geometry.y.values]
)
centerline_chainage = centerline_gdf[CHAINAGE_FIELD].values
centerline_tree = cKDTree(centerline_xy)
print(
    f"Loaded centerline: {len(centerline_gdf)} points, chainage range "
    f"{centerline_chainage.min():.0f}-{centerline_chainage.max():.0f} m"
)

# 3. REQUIRED PIXC VARIABLES — checked against the first granule
REQUIRED_VARS = [
    "latitude",
    "longitude",
    "height",
    "classification",
    "geoid",
    "solid_earth_tide",
    "load_tide_fes",
    "pole_tide",
    "phase_noise_std",
    "dheight_dphase",
    "bright_land_flag",
    "layover_impact",
]


def check_variable_names(nc_path):
    ds = xr.open_dataset(nc_path, group="pixel_cloud")
    available = set(ds.variables.keys())
    ds.close()
    missing = [v for v in REQUIRED_VARS if v not in available]
    if missing:
        print("\n!!! VARIABLE NAME MISMATCH !!!")
        print(f"Missing from pixel_cloud group: {missing}")
        print(f"Available variables include: {sorted(available)[:40]} ...")
        raise SystemExit("Stopped: fix variable names before batch processing.")
    print("Variable name check passed against first granule.")


check_variable_names(nc_files[0])


# 4. MODE / BIMODALITY DETECTION WITH GUARDRAILS
def find_peak_and_modes(values, bw_method=None):
    """Returns (main_peak, sorted_mode_locations, valley_between_top_two)."""
    if len(values) < 5:
        return (float(np.median(values)) if len(values) else None), [], None

    kde = gaussian_kde(values, bw_method=bw_method)
    xs = np.linspace(values.min(), values.max(), 500)
    ys = kde(xs)

    max_idx = argrelextrema(ys, np.greater)[0]
    if len(max_idx) == 0:
        peak_x = xs[np.argmax(ys)]
        return peak_x, [peak_x], None

    modes_x = xs[max_idx]
    modes_y = ys[max_idx]
    order = np.argsort(modes_y)[::-1]
    modes_x = modes_x[order]
    main_peak = modes_x[0]

    valley = None
    if len(modes_x) >= 2:
        lo, hi = sorted(modes_x[:2])
        between = (xs > lo) & (xs < hi)
        if between.any():
            valley = xs[between][np.argmin(ys[between])]

    return main_peak, list(modes_x), valley


def guarded_bimodal_cut(values):
    """
    Returns (final_values, bimodal_status, cutoff_or_None).
    bimodal_status is one of:
      'unimodal'                          - single peak, nothing to cut
      'too_few_points_for_check'          - n < MIN_POINTS_FOR_BIMODAL_CHECK
      'modes_too_close_no_cut'            - 2 modes but < MIN_MODE_SEPARATION apart
      'cut_applied'                       - genuine artifact mode removed
      'cut_rejected_excessive_loss'       - would-be cut kept < MIN_FINAL_FRACTION,
                                             so the FULL set is kept instead (with a
                                             note to QC this date manually)
    """
    n = len(values)
    if n < MIN_POINTS_FOR_BIMODAL_CHECK:
        return values, "too_few_points_for_check", None

    peak, modes, valley = find_peak_and_modes(values)
    if valley is None or len(modes) < 2:
        return values, "unimodal", None

    lo, hi = sorted(modes[:2])
    if (hi - lo) < MIN_MODE_SEPARATION:
        return values, "modes_too_close_no_cut", round(valley, 3)

    cut_values = values[values < valley]
    fraction_kept = len(cut_values) / n if n else 0

    if fraction_kept < MIN_FINAL_FRACTION:
        return values, "cut_rejected_excessive_loss", round(valley, 3)

    return cut_values, "cut_applied", round(valley, 3)


# 5. PER-GRANULE PROCESSING
def process_granule(nc_path):
    date_str, full_ts = get_acquisition_datetime(nc_path)
    row = {"source_file": os.path.basename(nc_path), "date": date_str, "timestamp": full_ts}

    try:
        ds = xr.open_dataset(nc_path, group="pixel_cloud")
    except Exception as e:
        row["status"] = f"unreadable: {e}"
        return row, None

    point_dim = ds["latitude"].dims[0]
    n_raw = ds["latitude"].shape[0]
    row["n_raw"] = n_raw

    lat = ds["latitude"].values
    lon = ds["longitude"].values

    # cheap bbox prefilter using AOI bounds, before building the full frame
    minx, miny, maxx, maxy = aoi_bounds
    bbox_mask = (lon >= minx) & (lon <= maxx) & (lat >= miny) & (lat <= maxy)
    row["n_after_aoi_bbox"] = int(bbox_mask.sum())
    if not bbox_mask.any():
        row["status"] = "empty_outside_aoi_bbox"
        ds.close()
        return row, None

    df = pd.DataFrame(
        {
            "lat": lat[bbox_mask],
            "lon": lon[bbox_mask],
            "height": ds["height"].values[bbox_mask],
            "classification": ds["classification"].values[bbox_mask],
            "geoid": ds["geoid"].values[bbox_mask],
            "solid_earth_tide": ds["solid_earth_tide"].values[bbox_mask],
            "load_tide_fes": ds["load_tide_fes"].values[bbox_mask],
            "pole_tide": ds["pole_tide"].values[bbox_mask],
            "phase_noise_std": ds["phase_noise_std"].values[bbox_mask],
            "dheight_dphase": ds["dheight_dphase"].values[bbox_mask],
            "bright_land_flag": ds["bright_land_flag"].values[bbox_mask],
            "layover_impact": ds["layover_impact"].values[bbox_mask],
        }
    )
    ds.close()

    # precise AOI polygon clip
    geom = gpd.points_from_xy(df["lon"], df["lat"])
    gdf = gpd.GeoDataFrame(df, geometry=geom, crs="EPSG:4326")
    gdf = gdf[gdf.geometry.within(aoi_union_4326)]
    row["n_after_aoi_polygon"] = len(gdf)
    if gdf.empty:
        row["status"] = "empty_after_aoi_polygon_clip"
        return row, None

    # Step 6: quality filter
    gdf = gdf[
        gdf["classification"].isin(KEEP_CLASSIFICATION)
        & (gdf["bright_land_flag"] == BRIGHT_LAND_FLAG_OK)
        & (gdf["layover_impact"] < LAYOVER_IMPACT_MAX)
    ]
    row["n_after_quality"] = len(gdf)
    if gdf.empty:
        row["status"] = "empty_after_quality_filter"
        return row, None

    # Step 4-5: WSE + per-pixel uncertainty
    gdf["wse_true"] = (
        gdf["height"]
        - gdf["geoid"]
        - gdf["solid_earth_tide"]
        - gdf["load_tide_fes"]
        - gdf["pole_tide"]
    )
    gdf["h_unc"] = gdf["phase_noise_std"] * gdf["dheight_dphase"]

    # Step 7: adaptive WSE window (histogram-based only, no staff gauge)
    if APPLY_WSE_WINDOW:
        peak, modes, _ = find_peak_and_modes(gdf["wse_true"].values)
        if peak is None:
            row["status"] = "peak_detection_failed"
            return row, None
        row["histogram_peak_wse"] = round(peak, 3)
        gdf = gdf[
            (gdf["wse_true"] >= peak - WSE_WINDOW_HALFWIDTH)
            & (gdf["wse_true"] <= peak + WSE_WINDOW_HALFWIDTH)
        ]
    row["n_after_wse_window"] = len(gdf)
    if gdf.empty:
        row["status"] = "empty_after_wse_window"
        return row, None

    # reproject to UTM for distance work
    gdf = gdf.set_crs("EPSG:4326").to_crs(UTM_CRS)

    # Step 8: chainage assignment
    pts_xy = np.column_stack([gdf.geometry.x.values, gdf.geometry.y.values])
    dist, idx = centerline_tree.query(pts_xy, k=1)
    gdf["near_dist"] = dist
    gdf["chainage"] = np.where(dist <= CHAINAGE_JOIN_RADIUS, centerline_chainage[idx], np.nan)

    # Step 9: transect window
    transect = gdf[
        (gdf["chainage"] >= TRANSECT_CHAINAGE_MIN)
        & (gdf["chainage"] <= TRANSECT_CHAINAGE_MAX)
        & (gdf["near_dist"] <= TRANSECT_NEAR_DIST_MAX)
    ].copy()
    row["n_transect"] = len(transect)
    if transect.empty:
        row["status"] = "empty_at_transect"
        return row, None

    # Step 10: guarded bimodal cut
    final_values, bimodal_status, cutoff = guarded_bimodal_cut(transect["wse_true"].values)
    transect_final = (
        transect[transect["wse_true"].isin(final_values)]
        if bimodal_status == "cut_applied"
        else transect
    )
    row["bimodal_status"] = bimodal_status
    row["bimodal_cutoff"] = cutoff if cutoff is not None else ""

    row["n_final"] = len(transect_final)
    if transect_final.empty:
        row["status"] = "empty_after_bimodal_step"
        return row, None

    # Step 11: extract WSE stats
    wse_vals = transect_final["wse_true"].values
    n = len(wse_vals)
    row["wse_mean"] = round(float(np.mean(wse_vals)), 4)
    row["wse_median"] = round(float(np.median(wse_vals)), 4)
    row["wse_std"] = round(float(np.std(wse_vals, ddof=1)), 4) if n > 1 else 0.0
    row["wse_sem"] = round(row["wse_std"] / np.sqrt(n), 4) if n > 1 else np.nan
    row["mean_h_unc"] = round(float(np.mean(transect_final["h_unc"])), 4)

    # usability flag: the single field to filter on for thesis
    row["usable_for_thesis"] = bool(
        n >= 10 and bimodal_status not in ("cut_rejected_excessive_loss",)
    )
    row["status"] = "ok"

    if SAVE_PER_DATE_POINTS:
        out_csv = os.path.join(RESULTS_DIR, f"wse_points_{full_ts}.csv")
        transect_final.drop(columns="geometry").to_csv(out_csv, index=False)

    if AUTO_QC_PLOT_FLAGGED_DATES and bimodal_status in (
        "cut_applied",
        "cut_rejected_excessive_loss",
    ):
        save_qc_plot(date_str, full_ts, transect["wse_true"].values, cutoff, bimodal_status)

    return row, transect_final


# 6. QC PLOT
def save_qc_plot(date_str, full_ts, values, cutoff, bimodal_status):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(values, bins=40, color="steelblue", alpha=0.7)
    if cutoff:
        ax.axvline(cutoff, color="red", linestyle="--", label=f"detected valley {cutoff:.2f} m")
    ax.set_xlabel("wse_true (m)")
    ax.set_ylabel("count")
    ax.set_title(f"{date_str} — {bimodal_status}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, f"qc_{bimodal_status}_{full_ts}.png"), dpi=150)
    plt.close(fig)


# 7. MAIN LOOP
summary_rows = []
for nc_path in tqdm(nc_files, desc="Processing SWOT PIXC granules"):
    try:
        row, _ = process_granule(nc_path)
    except Exception as e:
        row = {
            "source_file": os.path.basename(nc_path),
            "date": get_acquisition_datetime(nc_path)[0],
            "status": f"error: {e}",
        }
    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows).sort_values("date")
master_log_path = os.path.join(RESULTS_DIR, "master_log_wse.csv")
summary_df.to_csv(master_log_path, index=False)

ok = (summary_df["status"] == "ok").sum()
usable = summary_df.get("usable_for_thesis", pd.Series(dtype=bool)).fillna(False).sum()
print(
    f"\nDone. {ok}/{len(nc_files)} dates produced a WSE; {usable}/{len(nc_files)} flagged usable_for_thesis=True."
)
print(f"Master log: {master_log_path}")
print(f"QC plots (only for flagged bimodal dates): {RESULTS_DIR}/qc_*.png")

print("\n--- First 5 rows ---")
print(summary_df.head().to_string())
print("\n--- bimodal_status breakdown ---")
if "bimodal_status" in summary_df.columns:
    print(summary_df["bimodal_status"].value_counts())
