# Task Data License & Provenance

The files under `bundle/public/` (task text, input resources) and
`bundle/private/` (scoring references) are **task data**, distinct from the code.

## Provenance

- Vector tasks derive from GIS textbook teaching datasets (campus, administrative
  district, metro/bus network).
- Raster tasks derive from textbook imagery (NDVI/NDWI bands) and DEM tiles.
- The textbook-derived tasks (unified IDs 41–50) were prepared from legacy
  textbook exercise data supplied for this study; only input datasets were used,
  and the source `Result/result` folders were deliberately excluded.

## Reference correctness

The private references are author-generated independent Python workflows, not
externally measured ground truth. They are a reproducibility baseline, not a claim
of geographic accuracy.

## Reuse terms

**Pending confirmation.** The original source datasets may carry their own
licenses. Before redistributing `bundle/` beyond this benchmark, confirm the
license of each source dataset and, if required, replace inputs with openly
licensed equivalents (e.g. OpenStreetMap, SRTM, Copernicus imagery). The code in
`src/`, `reference/`, and `scripts/` is MIT-licensed and unaffected.

If you are the dataset owner, replace this file with the applicable license terms.
