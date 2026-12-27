# Online Resource 2: code and data

"From Agro-Climatic Zone to Export Market: Crop Clusters, Market Infrastructure and Trade in Maharashtra, India"

## Run it
1. Install Python 3.9 or later.
2. In this folder, run `pip install -r requirements.txt`
3. Run `python article1_analysis.py`

The script reads `data` and writes tables, figures and `results.txt` to `results`. The folder already holds the output of one run.

## Data files and their sources
| File | Holds | Source |
|---|---|---|
| districts.csv | Zone | Ministry of Agriculture (2006), Lok Sabha Question 996 |
| districts.csv | Area, bank offices, cropping intensity | Economic Survey of Maharashtra 2025-26, Section D, from p. 314 |
| districts.csv | Road length, farm credit, per capita income | Economic Survey 2025-26, Annexures 9.3, 6.2 and 3.9 |
| districts.csv | Pack houses | PwC study for APEDA (2015), Appendix 1B |
| districts.csv | Coordinates | GeoNames |
| product_clusters.csv | Districts named for 18 products | Draft Agriculture Export Policy of Maharashtra, pp. 24-26 |
| public_centres.csv | 45 centres and tonnes handled | MSAMB Annual Report 2022-23, pp. 18-23 |
| exports.csv | State and India exports | Economic Survey 2024-25 (first two years) and 2025-26, Table 7.26 (2024-25) |
| production_000t.csv | Fruit and vegetable output, thousand tonnes | RBI Handbook of Statistics on Indian States, Tables 74 and 75 |
| village_survey.csv | Farmers affected by lack of market access | Pramanik et al. (2025), Table 5 |
| other_inputs.csv | Eight single values | Named in the file |

## Coded or corrected by hand
- The 18 products, the zones of newer districts and the zone of each public centre were coded from the documents.
- Four pack houses listed under Pune, the board's head office, were moved to Ratnagiri, Sindhudurg, Latur and Navi Mumbai. Seven units in the Mumbai area are outside the 34 districts.
- Pomegranate export value of the state for 2023-24 is blank, because the printed figure is higher than that of India.
- Coordinates are those of the district headquarters. Sawantwadi stands for Sindhudurg and Alibag for Raigad.

## Not produced by this code
- Tables 1, 2, 7 and 9 of the article hold text or published values.
- Numbers quoted with a citation, such as market yards or the farmer's share of the price, were copied from the source.
- Online Resource 1 shows districts.csv (with distance calculated), product_clusters.csv and public_centres.csv as tables.
