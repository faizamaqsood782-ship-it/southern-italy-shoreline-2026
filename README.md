# The 2026 shoreline of southern Italy, Sicily and Sardinia

Position of the shoreline in 2026 along the whole coast of eight Italian regions (Abruzzo, Molise, Campania, Puglia,
Basilicata, Calabria, Sicilia and Sardegna, with the smaller islands), mapped from all Sentinel-2 images of the year.

![Overview](report/figures/overview.png)

| | |
|---|---|
| Shoreline mapped | 6,999 km, along 4,890 km of ISTAT coastline |
| Coverage | 99.2 % of the ISTAT coastline has a 2026 line within 250 m |
| Images | Sentinel-2 L2A, January to December 2026, 80–950 scenes per unit |
| Median error at 347 checkpoints in Puglia | 6 m sandy, 10 m rocky, 8 m artificial coast (mean 7, 16 and 17 m) |
| Estimated uncertainty | 19–27 m per unit |

**Read the full report: [Report_2026_shoreline.pdf](report/Report_2026_shoreline.pdf)**

## Shoreline files (`results/`)

- `shorelines_2026_southern_italy.gpkg`: all regions together (WGS 84, EPSG:4326)
- `shapefile/`: the same data as a Shapefile, with shorter field names
- one folder per region: GeoPackage (UTM 33N, EPSG:32633; Sardegna UTM 32N, EPSG:32632), KML for Google Earth, overview map
- `summary_by_unit.csv`, `summary_by_region.csv`

Main fields: `unit`, `region`, `province`, `images_from`, `images_to`, `scenes`, `threshold` (used), `thr_otsu` (automatic value),
`uncert_m`, `istat_coast_km`, `shoreline_km`, `coverage_pct`, `quality` (`ok` or `check`), `note`.

### Before using the line

- It is the typical position in 2026 (annual median), not the position on one day, and it is not corrected for tide.
- Accuracy was measured only in Puglia, and the same checkpoints helped to choose the settings. Elsewhere the line was checked
  by eye on the images.
- At the checkpoints the line lies on average 5 m (sandy) to 16 m (artificial) seaward of the orthophoto waterline.
- It also follows harbour piers, river banks and lagoon inlets within 1 km of the coast. Remove them before measuring change.
- `quality = check` (about 60 km near Trapani): salt pans and a shallow lagoon, where the line is often not the open-sea shoreline.
- Islets below 0.02 km², some thin piers and most detached breakwaters are not mapped.

## Method

1. Annual median of cloud-free Sentinel-2 images (green, red, near infrared; 10 m), within 1.5 km of the coast.
2. Water index NDWI, with a Canny–Otsu threshold from the edges near the coast, never below 0. In 35 of the 49 units the automatic value was
   below 0, so 0 was used.
3. Near-infrared check: bright pixels (reflectance above 0.15) are never water, very dark ones (below 0.04) always are. It keeps
   the line at the water's edge on wide grey beaches.
4. The open sea is separated from inland water, islands are kept, and the land/sea boundary is traced as a sub-pixel contour.

## Running the code

```
conda env create -f environment.yml
conda activate shoreline-2026
```

| Step | Command |
|---|---|
| 1. Composites, one unit at a time | `python scripts/build_sentinel2_composites.py --config config/units/s26_bari.yaml` |
| 2. Shorelines of all units | `python scripts/extract_all.py` |
| 3. Regional files and summary tables | `python scripts/package_regions.py` |
| 4. Checks of the final files | `python scripts/check_results.py` |
| 5. Figures and tables of the report | `python scripts/report_figures.py`, `python scripts/report_figures_more.py example accuracy views regions` |

Step 1 needs a Google Earth Engine account: put your project name in the environment variable `EE_PROJECT`.
Steps 3 and 4 need all 49 units.

Units and settings are in `config/units/`. They were made with `scripts/setup_units.py`, and the tidal ranges with
`scripts/tide_range_from_constituents.py`; you need these two only to change the study area or the tide data.

### Not included

- Sentinel-2 composites (2.3 GB): step 1 rebuilds them.
- ISTAT boundaries: download "Confini delle unità amministrative a fini statistici al 1 gennaio 2026" (generalised version) from ISTAT and
  unzip it in `data/raw/boundaries/istat_2026/`. Steps 2 and 5 need it.
- ISPRA tide tables (PDF): needed only for `tide_range_from_constituents.py`; the tidal ranges are in `data/processed/tide/`.
- Orthophotos of Puglia: `data/validation/checkpoint_errors.csv` gives the error at each checkpoint (`error_m`, positive = seaward;
  `error_before_m` = without the near-infrared check and the lower limit).
- The lines without the near-infrared check, used only for Figure 4 of the report (`report_figures_more.py check`).

## Sources

Contains modified Copernicus Sentinel data: 2026 for the shoreline; 2018 and 2019 only for the accuracy test in Puglia. Administrative boundaries: ISTAT, 2026. Tidal constituents: ISPRA, Rete Mareografica
Nazionale. Orthophotos: AGEA and Regione Puglia, 2019. Full references are in the report.

## Author and licence

Faiza Hasin, DICATECh, Politecnico di Bari. Released under the [MIT licence](LICENSE).
