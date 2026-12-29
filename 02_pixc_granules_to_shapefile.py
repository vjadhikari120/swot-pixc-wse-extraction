"""SWOT PIXC (Pixel Cloud) — Per-Date / Per-Granule Export
SHAPEFILE + CSV, all usable attribute fields, one file per acquisition
"""

import glob
import os
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import Point
from tqdm import tqdm

# 0. SETTINGS
DATA_DIR = os.environ.get("THESIS_DATA_DIR", "data")

AOI_SHP_PATH = os.path.join(DATA_DIR, "psscenes_and_swot", "aoi", "new_aoi.shp")
NC_DIR = os.path.join(DATA_DIR, "psscenes_and_swot", "swot_PIXC", "zips")
RESULTS_DIR = os.path.join(DATA_DIR, "psscenes_and_swot", "swot_PIXC", "pixc_shpfiles_extracted")

os.makedirs(RESULTS_DIR, exist_ok=True)

aoi_gdf = gpd.read_file(AOI_SHP_PATH)
if aoi_gdf.crs is None:
    raise SystemExit(f"AOI file has no CRS defined — set one before proceeding: {AOI_SHP_PATH}")
aoi_gdf_4326 = aoi_gdf.to_crs("EPSG:4326")
aoi_union_4326 = aoi_gdf_4326.geometry.union_all()

KEEP_CLASSIFICATION = [3, 4, 6, 7]  # 3 = water near land, 4 = open water
UTM_CRS = "EPSG:32645"  # UTM Zone 45N — Nepal

# 1. COLLECT ALL .nc FILES (recursive — catches subfolders too)
nc_files = glob.glob(os.path.join(NC_DIR, "**", "*.nc"), recursive=True)
nc_files = sorted(set(nc_files))
print(f"Found {len(nc_files)} .nc files to check")

if not nc_files:
    raise SystemExit(f"No .nc files found under {NC_DIR} — check the path.")

# 2. HELPER: acquisition date/time from filename
FNAME_DATE_RE = re.compile(r"(\d{8})T\d{6}")


def get_acquisition_datetime(nc_path):
    fname = os.path.basename(nc_path)
    m = FNAME_DATE_RE.search(fname)
    if m:
        full_ts = m.group(0)
        date_str = m.group(1)
        return date_str, full_ts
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


# 3. HELPER: load + filter one granule's pixel_cloud points
#    Keeps ALL usable fields — direct per-point, split multi-band,
#    and line-level fields joined via azimuth_index.
def load_pixc_points(nc_path, aoi_polygon, keep_classes, verbose=False):
    try:
        ds = xr.open_dataset(nc_path, group="pixel_cloud")
    except Exception as e:
        print(
            f"  Skipped (unreadable / missing pixel_cloud group): {os.path.basename(nc_path)} -> {e}"
        )
        return None

    required = ["latitude", "longitude", "classification"]
    missing = [v for v in required if v not in ds.variables]
    if missing:
        print(f"  Skipped (missing variables {missing}): {os.path.basename(nc_path)}")
        ds.close()
        return None

    point_dim = ds["latitude"].dims[0]

    data = {}
    line_vars = {}
    skipped_vars = []

    for var_name, var in ds.variables.items():
        dims = var.dims
        values = var.values

        if dims == (point_dim,):
            if values.dtype.kind == "S":
                values = np.char.decode(values, "utf-8", errors="ignore")
            data[var_name] = values
            if verbose:
                print(f"  Added field: {var_name}")

        elif len(dims) == 2 and dims[0] == point_dim:
            n_bands = values.shape[1]
            for b in range(n_bands):
                data[f"{var_name}_{b+1}"] = values[:, b]
            if verbose:
                print(f"  Added field: {var_name} (split into {n_bands} bands)")

        elif point_dim not in dims and len(dims) == 1:
            line_vars[var_name] = values

        else:
            skipped_vars.append(var_name)
            if verbose:
                print(
                    f"  Skipping variable '{var_name}' - dimension mismatch (shape: {values.shape})"
                )

    ds.close()

    if line_vars and "azimuth_index" in data:
        az_idx = np.asarray(data["azimuth_index"]).astype(int)
        for var_name, values_line in line_vars.items():
            L = values_line.shape[0]
            idx_clipped = np.clip(az_idx, 0, L - 1)
            joined = values_line[idx_clipped]
            if joined.dtype.kind == "S":
                joined = np.char.decode(joined, "utf-8", errors="ignore")
            data[var_name] = joined
            if verbose:
                print(f"  Added field: {var_name} (joined via azimuth_index)")
    elif line_vars:
        skipped_vars.extend(line_vars.keys())

    df = pd.DataFrame(data)

    if "classification" not in df.columns:
        return None

    df = df[df["classification"].isin(keep_classes)]
    if df.empty:
        return None

    minx, miny, maxx, maxy = aoi_polygon.bounds
    df = df[
        (df["longitude"] >= minx)
        & (df["longitude"] <= maxx)
        & (df["latitude"] >= miny)
        & (df["latitude"] <= maxy)
    ]
    if df.empty:
        return None

    geometry = [Point(xy) for xy in zip(df["longitude"], df["latitude"])]
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")

    gdf = gdf[gdf.geometry.within(aoi_polygon)]
    if gdf.empty:
        return None

    return gdf


# Helper: shapefile-safe field names (10-char limit, collision-safe)
def make_shp_safe_columns(gdf_in):
    rename_map = {}
    seen = set()
    for col in gdf_in.columns:
        if col == "geometry":
            continue
        base = col[:10]
        name = base
        i = 1
        while name in seen:
            suffix = f"_{i}"
            name = base[: 10 - len(suffix)] + suffix
            i += 1
        seen.add(name)
        rename_map[col] = name
    return gdf_in.rename(columns=rename_map), rename_map


# 4. MAIN LOOP — one .shp + .csv per granule/date, skip empty ones
summary_rows = []
written_count = 0
skipped_count = 0
field_map_saved = False

for i, nc_path in enumerate(tqdm(nc_files, desc="Processing granules")):
    fname = os.path.basename(nc_path)
    date_str, full_ts = get_acquisition_datetime(nc_path)

    # verbose field-listing only on the first file, just to confirm field coverage once
    gdf = load_pixc_points(nc_path, aoi_union_4326, KEEP_CLASSIFICATION, verbose=(i == 0))

    if gdf is None:
        skipped_count += 1
        summary_rows.append(
            {
                "source_file": fname,
                "date": date_str,
                "timestamp": full_ts,
                "n_points": 0,
                "status": "skipped_no_points_in_aoi",
            }
        )
        continue

    gdf["source_file"] = fname
    gdf_utm = gdf.to_crs(UTM_CRS)

    out_base = f"narayani_pixc_{full_ts}"

    # Shapefile export
    gdf_utm_shp, shp_field_map = make_shp_safe_columns(gdf_utm)
    shp_out = os.path.join(RESULTS_DIR, out_base + ".shp")
    shp_ok = True
    try:
        gdf_utm_shp.to_file(shp_out, driver="ESRI Shapefile")
        if not field_map_saved:
            pd.DataFrame(
                [{"original_field": k, "shapefile_field": v} for k, v in shp_field_map.items()]
            ).to_csv(os.path.join(RESULTS_DIR, "_shapefile_field_name_map.csv"), index=False)
            field_map_saved = True
    except Exception as e:
        print(f"  Shapefile export failed for {out_base}: {e}")
        shp_ok = False

    # CSV export (full field names, no truncation, no geometry column)
    csv_out = os.path.join(RESULTS_DIR, out_base + ".csv")
    gdf_csv = gdf_utm.drop(columns="geometry").copy()
    gdf_csv["x_utm"] = gdf_utm.geometry.x
    gdf_csv["y_utm"] = gdf_utm.geometry.y
    gdf_csv.to_csv(csv_out, index=False)

    written_count += 1
    summary_rows.append(
        {
            "source_file": fname,
            "date": date_str,
            "timestamp": full_ts,
            "n_points": len(gdf_utm),
            "status": "written" if shp_ok else "csv_only_shapefile_failed",
        }
    )

# 5. SUMMARY LOG
summary_df = pd.DataFrame(summary_rows).sort_values(["date", "timestamp"])
summary_path = os.path.join(RESULTS_DIR, "_processing_summary.csv")
summary_df.to_csv(summary_path, index=False)

print(f"\nDone.")
print(f"  Granules with points in AOI (files written): {written_count}")
print(f"  Granules skipped (no points in AOI / unreadable): {skipped_count}")
print(f"  Output saved in: {RESULTS_DIR}")
print(f"  Summary log: {summary_path}")
