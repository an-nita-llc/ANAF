# Africa Datasets

Real-world training datasets for Africa will live here.

## Status

v0.1 supports only hardcoded tensors (`data` / `let`). The CSV dataset
loader (`load_csv`) is the planned **v0.2** feature.

## Planned format (v0.2)

- Plain CSV, one sample per row, comma-separated
- First columns: inputs (flat-packed per the `init` topology)
- Last column(s): targets
- Small and redistributable: keep files under ~1 MB, no proprietary
  or personally identifiable data
