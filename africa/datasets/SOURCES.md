# Dataset Sources

Every dataset committed to this repository is listed here with its
exact source, retrieval date, and license. Only open licenses are
accepted (CC0, CC-BY 4.0, public domain, MIT).

## Open-Meteo Archive API -- Monrovia, Liberia weather (2024)

- **URL:** https://archive-api.open-meteo.com/v1/archive?latitude=6.3005&longitude=-10.7969&start_date=2024-01-01&end_date=2024-12-31&daily=temperature_2m_mean,precipitation_sum&timezone=Africa%2FMonrovia
- **Retrieved:** 2026-12-30 (via tools/fetch_data.ps1)
- **License:** CC-BY 4.0 -- attribution: "Weather data by Open-Meteo.com"
- **Files:** monrovia_weather_2024.csv (raw),
  monrovia_weather_2024_norm.csv (normalized),
  monrovia_temp_pairs.csv (next-day pairs),
  scaling_params.json (min/max metadata)
## World Bank Open Data API -- Liberia indicators (1995-2024)

- **URLs:**
  - https://api.worldbank.org/v2/country/LBR/indicator/NY.GDP.MKTP.KD.ZG?format=json
  - https://api.worldbank.org/v2/country/LBR/indicator/FP.CPI.TOTL.ZG?format=json
- **Retrieved:** 2026-12-30 (via tools/fetch_data.ps1)
- **License:** CC-BY 4.0 -- attribution: "World Bank Open Data"
- **Files:** liberia_indicators_norm.csv, liberia_scaling_params.json
## Fisher Iris

- **URL:** https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv
- **License:** Public domain (Fisher, 1936; seaborn-data mirror)
- **Files:** iris.csv (raw), iris_onehot.csv (one-hot targets)

---
*Re-run "powershell -ExecutionPolicy Bypass -File tools\fetch_data.ps1"
to refresh the Open-Meteo and World Bank data.*
