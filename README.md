# SWOT PIXC: water surface elevation extraction

From raw SWOT L2 HR pixel cloud (PIXC) granules to one water surface elevation (WSE) per overpass at the Devghat site on the Narayani River. Includes the Earthdata download, per-date point export, the filtered WSE log and the geoid correction.

Part of the M.S. thesis on a SWOT-based virtual river gauging station on the Narayani (Gandaki) River at Devghat, Nepal.

## Scripts

| Script | What it does | Main outputs |
|---|---|---|
| `01_download_pixc_to_points.py` | Searches and downloads PIXC (versions C and D) with `earthaccess`, extracts the zips, converts to points and clips to the study area in UTM 45N. | narayani_pixc_points_UTM45N (.gpkg/.shp), summary CSV |
| `02_pixc_granules_to_shapefile.py` | Exports every acquisition from already-downloaded granules to a shapefile and CSV with all usable attribute fields. | one shapefile + CSV per date, processing summary, field-name map |
| `03_pixc_wse_extraction.py` | Direct pipeline from `.nc` granules to WSE. Classes 3-6, a histogram-based WSE window, a guarded bimodal cut and QC plots for flagged dates. | `master_log_wse.csv`, per-date point CSVs, QC PNGs |
| `04_daily_geoid_median.py` | Median geoid height per date for a list of target dates, used to put WSE on the profile datum. | `daily_geoid_median_selected.csv` |

## Data

Requires a free NASA Earthdata account for step 01 (`earthaccess` asks for the login on first use; nothing is stored in the code). Shapefiles for the area of interest and the centreline go in `THESIS_DATA_DIR/psscenes_and_swot/aoi/`. Granules are read from `psscenes_and_swot/swot_PIXC/zips`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Python 3.10 or newer. Set `THESIS_DATA_DIR` to the folder that holds the input data
(default `./data`) and `THESIS_OUTPUT_DIR` where results are written (default `./outputs`).

## Usage

```bash
python 01_download_pixc_to_points.py
python 03_pixc_wse_extraction.py
python 04_daily_geoid_median.py
```
Run the scripts in order. `02_pixc_granules_to_shapefile.py` is an alternative export if per-date shapefiles are needed.

## Author

Bijaya Adhikari, M.S. Geography and Anthropology, Louisiana State University.
