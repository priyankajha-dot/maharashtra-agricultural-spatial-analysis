# Maharashtra agricultural spatial analysis

Data and code for the article *Spatial mismatches between agricultural intensification, market accessibility and horticultural infrastructure in Maharashtra, India*.

The study covers 34 districts of Maharashtra. Mumbai City and Mumbai Suburban are excluded.

## Files

| File | Contents |
|---|---|
| `ICSSR_Article1_Analysis.ipynb` | Main analysis: rank correlations, Moran statistics, local maps, false discovery rate correction, gap index, regional gradients, missing pack house simulation and leave-one-out tests |
| `article1_analysis_final.py` | The main notebook exported as a script, for reading |
| `check_manuscript_cells.ipynb` | Additional checks in seven cells: Tables 3, 6, 7, 8 and S2, exact local tests and Fig. 9 |
| `check_manuscript_values.py` | The same checks, with an automatic comparison against the values printed in the article |
| `Data/District_Database_Final.csv` | Indicators for the 34 districts |
| `Data/Horticultural_Product_Clusters.csv` | Districts named for each of the 11 horticultural products |
| `Data/Public_Centres.csv` | The 42 public export and marketing centres in the study districts, 2022-23 |
| `Data/06_Missing_Infrastructure_Simulation.csv` | Simulation results shown in Fig. 9 |
| `results/district_results.csv` | District table read by the main notebook |
| `requirements.txt`, `Software_Versions.csv`, `Computational_Environment.txt` | Software environment |

## Run the checks

1. Install Python 3.14 and the packages: `pip install -r requirements.txt`
2. In this folder, run `python check_manuscript_values.py`

The script takes a few minutes, writes its output to `manuscript_check` and reports how many values agree with the article.

## Run the main notebook

Open `ICSSR_Article1_Analysis.ipynb` in this folder and start at the cell that reads `results/district_results.csv`. The earlier cells only display output of a preliminary script that is not part of this article. The notebook records the analysis as it was carried out, so some cells are exploratory. It downloads the district boundaries from geoBoundaries and needs an internet connection.

## Main columns of the district database

| Column | Meaning |
|---|---|
| `zone` | Agro-climatic zone |
| `area_000_km2` | District area, thousand sq km |
| `road_km`, `road_density` | Road length, km; km per 100 sq km |
| `farm_credit_crore`, `credit_density` | Planned farm credit, Rs crore; Rs crore per 1,000 sq km |
| `bank_offices_per_100000` | Bank offices per 100,000 people |
| `cropping_intensity_pct` | Cropping intensity, % |
| `income_per_capita_rs` | Per capita income, Rs (not available separately for Palghar) |
| `pack_houses`, `pack_density` | Listed pack houses; number per 1,000 sq km |
| `hort` | Number of horticultural product clusters (0 to 11) |
| `distance` | Great-circle distance to Jawaharlal Nehru Port, km |
| `index` | Market Access Index, 0 to 100 |
| `latitude`, `longitude` | District headquarters |

## Data sources

- Directorate of Economics and Statistics, *Economic Survey of Maharashtra 2025-26*: area, roads, farm credit, bank offices, cropping intensity and income
- Maharashtra State Agricultural Marketing Board, *Draft Agriculture Export Policy of Maharashtra*: product clusters
- Maharashtra State Agricultural Marketing Board, *Annual Report 2022-2023*: public centres
- PricewaterhouseCoopers (2015), study for APEDA: pack houses
- Ministry of Agriculture (2006), Lok Sabha Unstarred Question No. 996: agro-climatic zones
- GeoNames: coordinates
- geoBoundaries (gbOpen, India, ADM2, 2021; Open Database License 1.0): district boundaries

Four pack houses listed at the marketing board's head office in Pune were reassigned to the places where they operate. A zero means that no unit was listed, not that none exists.
