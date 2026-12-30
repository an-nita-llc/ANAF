# Africa Datasets

Real-world training datasets for Africa.

## Current datasets

| File | Description |
| :--- | :--- |
| `iris.csv` / `iris_onehot.csv` | Fisher Iris — 150 samples, 4 measurements, one-hot species targets. Public domain. |
| `african_macro/monrovia_weather_2024.csv` | Real daily weather, Monrovia, Liberia, 2024 (Open-Meteo, CC-BY 4.0) — raw units. |
| `african_macro/monrovia_weather_2024_norm.csv` | Same data, min-max normalized to [0,1] — ready for `load_csv`. |
| `african_macro/monrovia_temp_pairs.csv` | Next-day temperature pairs for prediction training. |
| `african_macro/scaling_params.json` | Min/max metadata for inference-time normalization of real-world inputs. |
| `african_macro/liberia_indicators_norm.csv` | Liberia annual GDP growth + inflation, 2002-2024 (World Bank, CC-BY 4.0), normalized. |
| `african_macro/liberia_scaling_params.json` | Min/max metadata for the Liberia indicators. |
| `qa/africa_qa.vocab` | Generated word/answer tables for `qa Africa` (62 words, 14 answers). |
| `qa/africa_qa_train.csv` | Generated multi-hot training rows (49 rows × 76 columns). |
| `qa/africa_qa_test.txt` | Held-out questions for honest evaluation (`tools/test_qa.ps1`). |
| `SOURCES.md` | Every dataset: exact URL, retrieval date, license. |

## The ingestion pipeline

`tools/fetch_data.ps1` (PowerShell, zero installs) downloads, cleans
(drops incomplete rows), normalizes every numeric column to [0,1],
writes scaling metadata, and regenerates SOURCES.md:

```powershell
powershell -ExecutionPolicy Bypass -File tools\fetch_data.ps1
```

Adding a new source: follow the fetch → clean → normalize → write →
document pattern in the script (World Bank indicators and more
Open-Meteo cities are the planned next sources).

## Rules

- `.anaf` handles **numbers only**: numeric-encode categorical labels
  (one-hot for classification targets — see `iris_onehot.csv`).
- **Normalize to [0,1]** before training — unnormalized inputs
  destabilize ReLU training (see the dying-ReLU warning in
  `africa/docs/ARCHITECTURE.md`).
- Small and redistributable: keep files under ~1 MB; open licenses only
  (CC0, CC-BY 4.0, public domain, MIT); document everything in SOURCES.md.
