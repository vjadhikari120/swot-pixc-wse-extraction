"""SWOT PIXC (Pixel Cloud) — Full Pipeline
Download (Version C + D) -> Extract -> Convert NetCDF -> Points -> UTM 45N
AOI: Narayani River area, lat 27.71, lon 84.42
"""

import glob
import os
import zipfile

import earthaccess
import geopandas as gpd
import pandas as pd
import xarray as xr
from shapely.geometry import Point
from tqdm import tqdm

# 0. SETTINGS
CENTER_LAT, CENTER_LON = 27.71, 84.42

# Search bbox: kept generous so we don't miss the swath containing the reach
SEARCH_BUFFER = 0.3
search_bbox = (
    CENTER_LON - SEARCH_BUFFER,
    CENTER_LAT - SEARCH_BUFFER,
    CENTER_LON + SEARCH_BUFFER,
    CENTER_LAT + SEARCH_BUFFER,
)

# Clip AOI: MUCH tighter — PIXC covers the full ~60km swath per granule,
# so without clipping, the output will be enormous and mostly useless
# (points far outside the actual study reach). Adjust as needed.
CLIP_BUFFER = 0.05  # ~5.5 km — tighten/loosen based on the reach length
clip_bbox = (
    CENTER_LON - CLIP_BUFFER,
    CENTER_LAT - CLIP_BUFFER,
    CENTER_LON + CLIP_BUFFER,
    CENTER_LAT + CLIP_BUFFER,
)

# Classification codes to KEEP (see SWOT PIXC product docs for full list):
#   1 = land, 2 = land near water, 3 = water near land,
#   4 = open water, 5 = dark water, 6 = low-coherence water near land,
#   7 = low-coherence water
# Default keeps the "confident water" classes. Adjust if you want dark water too.
KEEP_CLASSIFICATION = [3, 4]

UTM_CRS = "EPSG:32645"  # UTM Zone 45N — correct zone for Nepal (84°E central meridian)

DATA_DIR = os.environ.get("THESIS_DATA_DIR", "data")

BASE_DIR = os.path.join(DATA_DIR, "psscenes_and_swot", "swot_PIXC")
ZIP_DIR = os.path.join(BASE_DIR, "zips")
EXTRACT_DIR = os.path.join(BASE_DIR, "extracted")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

for d in [BASE_DIR, ZIP_DIR, EXTRACT_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)

# 1. AUTHENTICATE
auth = earthaccess.login()

# 2. SEARCH — Version C + Version D (same transition as RiverSP)
results_C = earthaccess.search_data(
    short_name="SWOT_L2_HR_PIXC_2.0",
    temporal=("2023-01-01", "2025-05-05"),
    bounding_box=search_bbox,
)

results_D = earthaccess.search_data(
    short_name="SWOT_L2_HR_PIXC_D",
    temporal=("2025-05-06", "2026-08-11"),
    bounding_box=search_bbox,
)

print(f"Version C granules: {len(results_C)}")
print(f"Version D granules: {len(results_D)}")

all_results = results_C + results_D
print(f"Total PIXC granules found: {len(all_results)}")

if len(all_results) == 0:
    raise SystemExit("0 granules found — check bbox/date range before proceeding.")

# Size warning
# PIXC granules are large (each can be 100s of MB - a few GB). Warn before
# committing to a full download.
print("\n*** WARNING: PIXC granules are much larger than RiverSP reach files.")
print(f"*** You are about to download {len(all_results)} granules.")
print("*** Consider testing with a handful of dates first if storage/bandwidth")
print("*** is a concern (see OPTIONAL TEST MODE below).\n")

# ---- OPTIONAL TEST MODE: uncomment to limit to first N granules for a dry run
# all_results = all_results[:5]

# 3. DOWNLOAD
files = earthaccess.download(all_results, local_path=ZIP_DIR)
print(f"Downloaded {len(files)} files to {ZIP_DIR}")

# 4. EXTRACT (only needed if files came as .zip; PIXC is often delivered
# as .nc directly — this step safely handles either case)
zip_files = glob.glob(os.path.join(ZIP_DIR, "*.zip"))
nc_files_direct = glob.glob(os.path.join(ZIP_DIR, "*.nc"))

print(f"\nFound {len(zip_files)} zip files and {len(nc_files_direct)} direct .nc files")

failed_zips = []
for z in tqdm(zip_files, desc="Extracting zips"):
    name = os.path.splitext(os.path.basename(z))[0]
    out_subdir = os.path.join(EXTRACT_DIR, name)
    os.makedirs(out_subdir, exist_ok=True)
    try:
        with zipfile.ZipFile(z, "r") as zf:
            zf.extractall(out_subdir)
    except zipfile.BadZipFile:
        failed_zips.append(z)

if failed_zips:
    print(f"{len(failed_zips)} zip(s) failed to extract:")
    for f in failed_zips:
        print(" ", f)

# Collect all .nc files from both extracted zips and any direct downloads
nc_files = glob.glob(os.path.join(EXTRACT_DIR, "**", "*.nc"), recursive=True) + nc_files_direct
nc_files = sorted(set(nc_files))
print(f"\nTotal .nc PIXC files to process: {len(nc_files)}")


# 5. CONVERT NETCDF PIXC -> POINT GEODATAFRAME (per granule)
def load_pixc_points(nc_path, clip_bbox, keep_classes):
    """
    Opens the 'pixel_cloud' group of a SWOT PIXC granule, filters by
    classification and clip bbox, returns a GeoDataFrame in EPSG:4326.
    Returns None if the file can't be read or has no matching points.
    """
    try:
        ds = xr.open_dataset(nc_path, group="pixel_cloud")
    except Exception as e:
        print(
            f"  Skipped (unreadable / missing pixel_cloud group): {os.path.basename(nc_path)} -> {e}"
        )
        return None

    required = ["latitude", "longitude", "height", "classification"]
    missing = [v for v in required if v not in ds.variables]
    if missing:
        print(f"  Skipped (missing variables {missing}): {os.path.basename(nc_path)}")
        ds.close()
        return None

    lat = ds["latitude"].values
    lon = ds["longitude"].values
    height = ds["height"].values
    classification = ds["classification"].values

    # optional extra fields if present — useful for later QC/analysis
    extra = {}
    for opt_var in ["water_frac", "cross_track", "sig0", "geoid"]:
        if opt_var in ds.variables:
            extra[opt_var] = ds[opt_var].values

    ds.close()

    df = pd.DataFrame(
        {
            "latitude": lat,
            "longitude": lon,
            "height": height,
            "classification": classification,
            **extra,
        }
    )

    # filter: classification
    df = df[df["classification"].isin(keep_classes)]

    # filter: clip to tight AOI bbox
    min_lon, min_lat, max_lon, max_lat = clip_bbox
    df = df[
        (df["longitude"] >= min_lon)
        & (df["longitude"] <= max_lon)
        & (df["latitude"] >= min_lat)
        & (df["latitude"] <= max_lat)
    ]

    if df.empty:
        return None

    df["source_file"] = os.path.basename(nc_path)

    geometry = [Point(xy) for xy in zip(df["longitude"], df["latitude"])]
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
    return gdf


all_gdfs = []
skipped_empty = 0

for nc_path in tqdm(nc_files, desc="Converting NetCDF -> points"):
    gdf = load_pixc_points(nc_path, clip_bbox, KEEP_CLASSIFICATION)
    if gdf is None:
        skipped_empty += 1
        continue
    all_gdfs.append(gdf)

print(f"\n{len(all_gdfs)} granules produced points within the AOI")
print(f"{skipped_empty} granules skipped (no matching points / unreadable)")

if not all_gdfs:
    raise SystemExit(
        "No PIXC points found within the clip AOI. "
        "Try widening CLIP_BUFFER or checking KEEP_CLASSIFICATION."
    )

# 6. REPROJECT TO UTM 45N AND EXPORT
combined = pd.concat(all_gdfs, ignore_index=True)
combined_gdf = gpd.GeoDataFrame(combined, geometry="geometry", crs="EPSG:4326")
combined_gdf_utm = combined_gdf.to_crs(UTM_CRS)

print(f"\nTotal points in combined dataset: {len(combined_gdf_utm)}")

# ---- Export as single shapefile (note: shapefiles have a 2GB / field-width
# limit — if this dataset is very large, use the GeoPackage export instead) ----
shp_out = os.path.join(RESULTS_DIR, "narayani_pixc_points_UTM45N.shp")
try:
    combined_gdf_utm.to_file(shp_out)
    print(f"Saved shapefile -> {shp_out}")
except Exception as e:
    print(f"Shapefile export failed (likely too large): {e}")
    print("Falling back to GeoPackage export only.")

# ---- Export as GeoPackage (recommended for large point counts — no size cap,
# no field name truncation, opens fine in ArcGIS Pro) ----
gpkg_out = os.path.join(RESULTS_DIR, "narayani_pixc_points_UTM45N.gpkg")
combined_gdf_utm.to_file(gpkg_out, driver="GPKG", layer="pixc_points")
print(f"Saved GeoPackage -> {gpkg_out}")

# Also save a lightweight CSV (lat/lon/height/classification only) for quick inspection
csv_out = os.path.join(RESULTS_DIR, "narayani_pixc_points_summary.csv")
combined[["latitude", "longitude", "height", "classification", "source_file"]].to_csv(
    csv_out, index=False
)
print(f"Saved summary CSV -> {csv_out}")

print("\nDone.")
