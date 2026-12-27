#!/usr/bin/env python
# coding: utf-8

# In[ ]:


get_ipython().run_line_magic('pip', 'install -r requirements.txt')


# In[ ]:


get_ipython().run_line_magic('run', 'article1_analysis.py')


# In[ ]:


from IPython.display import Image, display

display(Image(filename="results/figure1_districts.png"))


# In[ ]:


from pathlib import Path
from IPython.display import Image, display

for file in sorted(Path("results").glob("figure*.png")):
    print(file.name)
    display(Image(filename=str(file), width=900))


# In[ ]:


import pandas as pd
from pathlib import Path
from IPython.display import display

for file in sorted(Path("results").glob("table*.csv")):
    print("\n", file.stem)
    display(pd.read_csv(file))


# In[ ]:


df = pd.read_csv("results/district_results.csv")

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)

display(df)


# In[ ]:


print("Number of districts:", len(df))
print("Number of variables:", df.shape[1])
print("Duplicate records:", df.duplicated().sum())

print("\nMissing values:")
display(df.isnull().sum())

print("\nDescriptive statistics:")
display(df.describe().round(2))


# In[ ]:


display(
    df.loc[
        df["income_per_capita_rs"].isna(),
        ["district", "zone", "income_per_capita_rs"]
    ]
)


# In[ ]:


print("Unique districts:", df["district"].nunique())
print("\nDistricts by agro-climatic zone:")
display(df["zone"].value_counts())


# In[ ]:


import seaborn as sns
import matplotlib.pyplot as plt

variables = {
    "hort": "Horticultural clusters",
    "all_clusters": "Total crop clusters",
    "cropping_intensity_pct": "Cropping intensity",
    "distance": "Distance from JNPT",
    "road_density": "Road density",
    "credit_density": "Credit density",
    "bank_offices_per_100000": "Bank offices",
    "pack_density": "Pack house density",
    "income_per_capita_rs": "Per capita income",
    "index": "Market access index"
}

data = df[list(variables)].rename(columns=variables)

corr = data.corr(method="spearman")

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 12

plt.figure(figsize=(13, 10))

sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
    linewidths=0.5,
    cbar_kws={"label": "Spearman correlation (ρ)"}
)

plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "results/Spearman_Correlation_Heatmap.png",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()


# In[ ]:


from IPython.display import Image, display

display(Image(
    filename="results/Spearman_Correlation_Heatmap.png",
    width=1000
))


# In[ ]:


get_ipython().run_line_magic('matplotlib', 'inline')


# In[ ]:


from scipy.stats import spearmanr
from itertools import combinations
from statsmodels.stats.multitest import multipletests
import pandas as pd

records = []

for x, y in combinations(data.columns, 2):

    pair = data[[x, y]].dropna()

    rho, p = spearmanr(pair[x], pair[y])

    records.append({
        "Variable 1": x,
        "Variable 2": y,
        "N": len(pair),
        "Spearman rho": rho,
        "p-value": p
    })

results = pd.DataFrame(records)

results["Adjusted p-value"] = multipletests(
    results["p-value"],
    method="fdr_bh"
)[1]

results["Significance"] = results[
    "Adjusted p-value"
].apply(
    lambda p: "***" if p < 0.001
    else "**" if p < 0.01
    else "*" if p < 0.05
    else "NS"
)

results = results.sort_values("Adjusted p-value")

display(results.round(4))

results.to_excel(
    "results/Spearman_Correlation_Significance.xlsx",
    index=False
)


# In[ ]:


import numpy as np
import pandas as pd
import geopandas as gpd
from libpysal.weights import KNN
from esda.moran import Moran
from statsmodels.stats.multitest import multipletests

# Load district dataset
df = pd.read_csv("results/district_results.csv")

# Create spatial dataset
gdf = gpd.GeoDataFrame(
    df.copy(),
    geometry=gpd.points_from_xy(
        df.longitude, df.latitude
    ),
    crs="EPSG:4326"
)

# Project coordinates into metres
gdf = gdf.to_crs("EPSG:32643")

# Select research indicators
variables = {
    "index": "Market Access Index",
    "hort": "Horticultural Clusters",
    "all_clusters": "Total Crop Clusters",
    "pack_density": "Pack House Density",
    "credit_density": "Credit Density",
    "road_density": "Road Density",
    "cropping_intensity_pct": "Cropping Intensity"
}

records = []

# Spatial weights sensitivity analysis
for k in [4, 5, 6]:

    w = KNN.from_dataframe(gdf, k=k)
    w = w.symmetrize()
    w.transform = "R"

    for col, label in variables.items():

        np.random.seed(42)

        mi = Moran(
            gdf[col].values,
            w,
            permutations=9999
        )

        records.append({
            "Variable": label,
            "Neighbours": k,
            "Moran I": mi.I,
            "Expected I": mi.EI,
            "Z-score": mi.z_sim,
            "Permutation p-value": mi.p_sim
        })

# Create results table
moran_results = pd.DataFrame(records)

# Correct for multiple comparisons
moran_results["Adjusted p-value"] = multipletests(
    moran_results["Permutation p-value"],
    method="fdr_bh"
)[1]

# Classify spatial patterns
def classify(row):

    if row["Adjusted p-value"] >= 0.05:
        return "Not significant"

    elif row["Moran I"] > row["Expected I"]:
        return "Spatial clustering"

    else:
        return "Spatial dispersion"

moran_results["Spatial Pattern"] = moran_results.apply(
    classify, axis=1
)

# Display results
display(moran_results.round(4))

# Export results
moran_results.to_excel(
    "results/Global_Morans_I.xlsx",
    index=False
)

print("Global Moran's I analysis completed successfully!")


# In[ ]:


import numpy as np
import pandas as pd
import geopandas as gpd

from libpysal.weights import KNN
from esda.moran import Moran_Local
from statsmodels.stats.multitest import multipletests

# Load processed district data
df = pd.read_csv("results/district_results.csv")

# Create geographic dataset
gdf = gpd.GeoDataFrame(
    df.copy(),
    geometry=gpd.points_from_xy(
        df.longitude, df.latitude
    ),
    crs="EPSG:4326"
).to_crs("EPSG:32643")

# Spatial weights: five nearest neighbours
w = KNN.from_dataframe(gdf, k=5)
w = w.symmetrize()
w.transform = "R"

variables = {
    "index": "Market Access",
    "hort": "Horticultural Clusters",
    "cropping_intensity_pct": "Cropping Intensity"
}

records = []

quadrants = {
    1: "High-High",
    2: "Low-High",
    3: "Low-Low",
    4: "High-Low"
}

for col, label in variables.items():

    lisa = Moran_Local(
        gdf[col].values,
        w,
        permutations=9999,
        seed=42,
        n_jobs=1,
        keep_simulations=True
    )

    # Two-sided permutation p-values
    simulations = lisa.sim
    observed = lisa.Is

    p_upper = (
        (simulations >= observed).sum(axis=0) + 1
    ) / 10000

    p_lower = (
        (simulations <= observed).sum(axis=0) + 1
    ) / 10000

    p_two = np.minimum(
        1, 2 * np.minimum(p_upper, p_lower)
    )

    for i in range(len(gdf)):

        records.append({
            "District": gdf.iloc[i]["district"],
            "Zone": gdf.iloc[i]["zone"],
            "Indicator": label,
            "Local Moran I": lisa.Is[i],
            "p-value": p_two[i],
            "Quadrant": quadrants[lisa.q[i]]
        })

lisa_results = pd.DataFrame(records)

# Multiple testing correction
lisa_results["Adjusted p-value"] = multipletests(
    lisa_results["p-value"],
    method="fdr_bh"
)[1]

lisa_results["Cluster"] = np.where(
    lisa_results["Adjusted p-value"] < 0.05,
    lisa_results["Quadrant"],
    "Not significant"
)

# Display results
display(lisa_results.round(4))

# Display cluster summary
display(
    pd.crosstab(
        lisa_results["Indicator"],
        lisa_results["Cluster"]
    )
)

# Save results
lisa_results.to_excel(
    "results/LISA_Cluster_Analysis.xlsx",
    index=False
)

print("LISA analysis completed successfully!")


# In[ ]:


get_ipython().run_line_magic('matplotlib', 'inline')

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 14
plt.rcParams["font.weight"] = "bold"

colors = {
    "High-High": "#D7191C",
    "Low-Low": "#2166AC",
    "High-Low": "#FDAE61",
    "Low-High": "#67A9CF",
    "Not significant": "#D9D9D9"
}

indicators = [
    "Market Access",
    "Horticultural Clusters",
    "Cropping Intensity"
]

fig, axes = plt.subplots(
    1, 3,
    figsize=(21, 8),
    sharex=True,
    sharey=True
)

for ax, indicator, panel in zip(
    axes, indicators, ["(a)", "(b)", "(c)"]
):

    subset = lisa_results[
        lisa_results["Indicator"] == indicator
    ]

    plot_data = df.merge(
        subset[["District", "Cluster"]],
        left_on="district",
        right_on="District"
    )

    for cluster, color in colors.items():

        points = plot_data[
            plot_data["Cluster"] == cluster
        ]

        ax.scatter(
            points["longitude"],
            points["latitude"],
            color=color,
            s=140,
            edgecolor="black",
            linewidth=0.5,
            zorder=3
        )

    # Label statistically significant districts
    for _, row in plot_data.iterrows():

        if row["Cluster"] != "Not significant":

            ax.annotate(
                row["district"],
                (row["longitude"], row["latitude"]),
                xytext=(5, 6),
                textcoords="offset points",
                fontsize=9
            )

    ax.set_title(
        f"{panel} {indicator}",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Longitude (°E)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.15)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[0].set_ylabel("Latitude (°N)")

legend_elements = [
    Line2D(
        [0], [0],
        marker="o",
        color="white",
        markerfacecolor=color,
        markeredgecolor="black",
        markersize=11,
        label=cluster
    )
    for cluster, color in colors.items()
]

fig.legend(
    handles=legend_elements,
    loc="lower center",
    ncol=5,
    frameon=False,
    fontsize=13
)

plt.tight_layout(rect=[0, 0.08, 1, 1])

plt.savefig(
    "results/LISA_Spatial_Clusters.png",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

plt.savefig(
    "results/LISA_Spatial_Clusters.pdf",
    bbox_inches="tight"
)

plt.show()


# In[ ]:


import requests
import geopandas as gpd
import json
from pathlib import Path

# Download boundary metadata
url = "https://www.geoboundaries.org/api/current/gbOpen/IND/ADM2/"

response = requests.get(url, timeout=60)
response.raise_for_status()
metadata = response.json()

# Create output folder
folder = Path("data/boundaries")
folder.mkdir(parents=True, exist_ok=True)

# Download full-resolution district boundaries
response = requests.get(
    metadata["gjDownloadURL"],
    timeout=300
)
response.raise_for_status()

file = folder / "India_Districts.geojson"
file.write_bytes(response.content)

# Save source metadata for reproducibility
(folder / "metadata.json").write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8"
)

# Read downloaded data
india = gpd.read_file(file)

print("District boundaries downloaded successfully!")
print("Total districts:", len(india))
print("Boundary year:", metadata["boundaryYearRepresented"])
print("Columns:", india.columns.tolist())

display(india.head())


# In[ ]:


import pandas as pd
import geopandas as gpd

# Load research database
df = pd.read_csv("results/district_results.csv")

# Load India district boundaries
india = gpd.read_file(
    "data/boundaries/India_Districts.geojson"
).to_crs("EPSG:4326")

# Create district headquarters points
points = gpd.GeoDataFrame(
    df[["district", "longitude", "latitude"]].copy(),
    geometry=gpd.points_from_xy(
        df.longitude,
        df.latitude
    ),
    crs="EPSG:4326"
)

# Match points with district polygons
matches = gpd.sjoin(
    points,
    india[["shapeName", "shapeID", "geometry"]],
    how="left",
    predicate="within"
)

# Display matching results
mapping = matches[
    ["district", "shapeName", "shapeID"]
].copy()

display(mapping)

print("Research districts:", df["district"].nunique())

print(
    "Matched boundary polygons:",
    mapping["shapeID"].nunique()
)

print(
    "Unmatched districts:",
    mapping["shapeID"].isna().sum()
)

print(
    "Repeated boundary matches:",
    mapping["shapeID"].dropna().duplicated().sum()
)


# In[ ]:


get_ipython().run_line_magic('matplotlib', 'inline')

import matplotlib.pyplot as plt

g = maharashtra.to_crs("EPSG:4326")

# Check representative point locations
pts = g.geometry.representative_point()

outside = g[
    ~(
        pts.x.between(72.5, 81.0) &
        pts.y.between(15.5, 22.2)
    )
]

print("Total polygons:", len(g))
print("Polygons outside Maharashtra extent:", len(outside))
print("Invalid geometries:", (~g.geometry.is_valid).sum())
print("Empty geometries:", g.geometry.is_empty.sum())

display(outside[["district", "shapeName", "shapeID"]])

# Visual verification
fig, ax = plt.subplots(figsize=(12, 10))

g.plot(
    ax=ax,
    color="#D9EAF7",
    edgecolor="black",
    linewidth=0.7
)

for _, row in g.iterrows():

    point = row.geometry.representative_point()

    ax.annotate(
        row["district"],
        (point.x, point.y),
        fontsize=8,
        ha="center"
    )

ax.set_title(
    "Maharashtra District Boundary Validation",
    fontsize=16,
    fontweight="bold"
)

ax.set_xlabel("Longitude (°E)")
ax.set_ylabel("Latitude (°N)")

plt.tight_layout()
plt.show()


# In[ ]:


get_ipython().run_line_magic('matplotlib', 'inline')
import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt

# All tables currently in the notebook
tables = {k: v for k, v in list(globals().items())
          if isinstance(v, pd.DataFrame) and not k.startswith("_")}
for k, v in tables.items():
    print(k, "|", type(v).__name__, "|", len(v), "rows |", list(v.columns)[:6])

# Matched table (34 districts) and boundary file (has geometry)
match = [k for k, v in tables.items()
         if {"district", "shapeID"} <= set(v.columns) and len(v) == 34]
bounds = [k for k, v in tables.items()
          if isinstance(v, gpd.GeoDataFrame) and "shapeID" in v.columns]

if not match or not bounds:
    print("\nTables not found: run all the cells above first, then this one again.")
else:
    m = tables[match[0]][["district", "shapeID"]]
    bname = max(bounds, key=lambda k: len(tables[k]))
    b = tables[bname]
    print("\nUsing:", match[0], "+", bname)

    geom = b.geometry.name
    maharashtra = b[["shapeName", "shapeID", geom]].merge(m, on="shapeID")
    g = maharashtra.to_crs("EPSG:4326")

    pts = g.geometry.representative_point()
    outside = g[~(pts.x.between(72.5, 81.0) & pts.y.between(15.5, 22.2))]
    print("Districts:", len(g))
    print("Polygons outside Maharashtra:", len(outside))
    print(outside[["district", "shapeName", "shapeID"]])

    ax = g.plot(edgecolor="black", facecolor="lightgreen", figsize=(9, 8))
    for name, p in zip(g["district"], pts):
        ax.annotate(name, (p.x, p.y), ha="center", fontsize=6)
    plt.tight_layout()
    plt.show()


# In[ ]:


get_ipython().run_line_magic('matplotlib', 'inline')

import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt

# Load research database
df = pd.read_csv("results/district_results.csv")

# Create spatial research database
maharashtra = india.merge(
    mapping[["district", "shapeID"]],
    on="shapeID",
    validate="one_to_one"
)

maharashtra = maharashtra.merge(
    df,
    on="district",
    validate="one_to_one"
)

maharashtra["geometry"] = (
    maharashtra.geometry.make_valid()
)

gdf = maharashtra.to_crs("EPSG:32643")

# Figure settings
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 14
plt.rcParams["font.weight"] = "bold"

fig, ax = plt.subplots(figsize=(14, 11))

# Market access choropleth
gdf.plot(
    column="index",
    cmap="YlGnBu",
    edgecolor="black",
    linewidth=0.6,
    legend=True,
    legend_kwds={
        "label": "Market Access Index (0–100)",
        "orientation": "horizontal",
        "shrink": 0.65,
        "pad": 0.02
    },
    vmin=0,
    vmax=100,
    ax=ax
)

# District labels
for _, row in gdf.iterrows():

    point = row.geometry.representative_point()

    ax.annotate(
        row["district"],
        xy=(point.x, point.y),
        ha="center",
        va="center",
        fontsize=8,
        color="white" if row["index"] > 50 else "black"
    )

# North arrow
ax.annotate(
    "N",
    xy=(0.95, 0.95),
    xytext=(0.95, 0.85),
    xycoords="axes fraction",
    ha="center",
    fontsize=18,
    arrowprops=dict(
        facecolor="black",
        width=3,
        headwidth=12
    )
)

# Scale bar
xmin, ymin, xmax, ymax = gdf.total_bounds

x = xmin + (xmax - xmin) * 0.05
y = ymin + (ymax - ymin) * 0.05

ax.plot(
    [x, x + 100000],
    [y, y],
    color="black",
    linewidth=4
)

ax.text(
    x + 50000,
    y + 10000,
    "100 km",
    ha="center",
    fontsize=12
)

ax.set_axis_off()

plt.tight_layout()

# Save publication-quality figures
plt.savefig(
    "results/Market_Access_Index_Map.png",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

plt.savefig(
    "results/Market_Access_Index_Map.pdf",
    bbox_inches="tight"
)

plt.show()


# In[ ]:


import numpy as np
import pandas as pd

from libpysal.weights import Queen
from esda.moran import Moran
from statsmodels.stats.multitest import multipletests

# Prepare spatial database
gdf = maharashtra.reset_index(drop=True).copy()

# Create Queen contiguity spatial weights
w_queen = Queen.from_dataframe(
    gdf,
    use_index=False
)

w_queen.transform = "R"

# Check spatial connectivity
print("Total districts:", w_queen.n)
print("Isolated districts:", w_queen.islands)
print("Connected components:", w_queen.n_components)
print("Average neighbours:", round(w_queen.mean_neighbors, 2))

if w_queen.islands:
    raise ValueError(
        "Isolated districts detected. Check geometry before analysis."
    )

# Research indicators
variables = {
    "index": "Market Access Index",
    "hort": "Horticultural Clusters",
    "all_clusters": "Total Crop Clusters",
    "pack_density": "Pack House Density",
    "credit_density": "Credit Density",
    "road_density": "Road Density",
    "cropping_intensity_pct": "Cropping Intensity"
}

records = []

for col, label in variables.items():

    np.random.seed(42)

    mi = Moran(
        gdf[col].values,
        w_queen,
        permutations=9999
    )

    # Explicit two-sided permutation test
    p_upper = (
        np.sum(mi.sim >= mi.I) + 1
    ) / (len(mi.sim) + 1)

    p_lower = (
        np.sum(mi.sim <= mi.I) + 1
    ) / (len(mi.sim) + 1)

    p_two = min(1, 2 * min(p_upper, p_lower))

    records.append({
        "Variable": label,
        "Moran I": mi.I,
        "Expected I": mi.EI,
        "Z-score": mi.z_sim,
        "Permutation p-value": p_two
    })

queen_results = pd.DataFrame(records)

# Correct for multiple comparisons
queen_results["Adjusted p-value"] = multipletests(
    queen_results["Permutation p-value"],
    method="fdr_bh"
)[1]

# Classification
queen_results["Spatial Pattern"] = np.where(
    queen_results["Adjusted p-value"] >= 0.05,
    "Not significant",
    np.where(
        queen_results["Moran I"] >
        queen_results["Expected I"],
        "Spatial clustering",
        "Spatial dispersion"
    )
)

display(queen_results.round(4))

# Export
queen_results.to_excel(
    "results/Queen_Global_Morans_I.xlsx",
    index=False
)

print("Queen contiguity analysis completed!")


# In[ ]:


get_ipython().run_line_magic('matplotlib', 'inline')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from esda.moran import Moran_Local
from statsmodels.stats.multitest import multipletests
from matplotlib.patches import Patch

# Select globally significant indicators
variables = {
    "index": "Market Access",
    "hort": "Horticultural Clusters",
    "cropping_intensity_pct": "Cropping Intensity"
}

quadrants = {
    1: "High-High",
    2: "Low-High",
    3: "Low-Low",
    4: "High-Low"
}

records = []

# Local Moran analysis
for col, label in variables.items():

    lisa = Moran_Local(
        gdf[col].values,
        w_queen,
        permutations=9999,
        seed=42,
        n_jobs=1,
        keep_simulations=True
    )

    sim = lisa.sim
    obs = lisa.Is

    p_upper = (
        (sim >= obs).sum(axis=0) + 1
    ) / 10000

    p_lower = (
        (sim <= obs).sum(axis=0) + 1
    ) / 10000

    p_two = np.minimum(
        1, 2 * np.minimum(p_upper, p_lower)
    )

    for i in range(len(gdf)):

        records.append({
            "District": gdf.iloc[i]["district"],
            "Indicator": label,
            "Local Moran I": lisa.Is[i],
            "p-value": p_two[i],
            "Quadrant": quadrants[lisa.q[i]]
        })

queen_lisa = pd.DataFrame(records)

# Multiple-testing correction
queen_lisa["Adjusted p-value"] = multipletests(
    queen_lisa["p-value"],
    method="fdr_bh"
)[1]

queen_lisa["Cluster"] = np.where(
    queen_lisa["Adjusted p-value"] < 0.05,
    queen_lisa["Quadrant"],
    "Not significant"
)

# Export statistical results
queen_lisa.to_excel(
    "results/Queen_LISA_Results.xlsx",
    index=False
)

# Map colours
colors = {
    "High-High": "#D7191C",
    "Low-Low": "#2166AC",
    "High-Low": "#FDAE61",
    "Low-High": "#67A9CF",
    "Not significant": "#D9D9D9"
}

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.weight"] = "bold"

fig, axes = plt.subplots(
    1, 3,
    figsize=(22, 9)
)

for ax, indicator, panel in zip(
    axes,
    variables.values(),
    ["(a)", "(b)", "(c)"]
):

    subset = queen_lisa[
        queen_lisa["Indicator"] == indicator
    ]

    plot_data = (
        gdf.merge(
            subset[["District", "Cluster"]],
            left_on="district",
            right_on="District"
        )
        .to_crs("EPSG:32643")
    )

    plot_data.plot(
        ax=ax,
        color=plot_data["Cluster"].map(colors),
        edgecolor="black",
        linewidth=0.55
    )

    # Label significant districts
    for _, row in plot_data.iterrows():

        if row["Cluster"] != "Not significant":

            point = row.geometry.representative_point()

            ax.annotate(
                row["district"],
                (point.x, point.y),
                ha="center",
                fontsize=8
            )

    ax.set_title(
        f"{panel} {indicator}",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_axis_off()

legend = [
    Patch(
        facecolor=color,
        edgecolor="black",
        label=cluster
    )
    for cluster, color in colors.items()
]

fig.legend(
    handles=legend,
    loc="lower center",
    ncol=5,
    frameon=False,
    fontsize=14
)

plt.tight_layout(rect=[0, 0.07, 1, 1])

plt.savefig(
    "results/Queen_LISA_Maps.png",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

plt.savefig(
    "results/Queen_LISA_Maps.pdf",
    bbox_inches="tight"
)

plt.show()

# Display cluster summary
display(
    pd.crosstab(
        queen_lisa["Indicator"],
        queen_lisa["Cluster"]
    )
)


# In[ ]:


print("Total LISA records:", len(queen_lisa))

print("\nMissing values:")
display(queen_lisa.isna().sum())

print("\nCluster summary:")
display(
    pd.crosstab(
        queen_lisa["Indicator"],
        queen_lisa["Cluster"]
    )
)


# In[ ]:


import numpy as np
import pandas as pd

from libpysal.weights import KNN
from esda.moran import Moran
from statsmodels.stats.multitest import multipletests

spatial_data = maharashtra.reset_index(drop=True).copy()

# Use district headquarters consistently
points = gpd.GeoDataFrame(
    spatial_data.copy(),
    geometry=gpd.points_from_xy(
        spatial_data.longitude,
        spatial_data.latitude
    ),
    crs="EPSG:4326"
).to_crs("EPSG:32643")

variables_global = {
    "index": "Market Access Index",
    "hort": "Horticultural Clusters",
    "all_clusters": "Total Crop Clusters",
    "pack_density": "Pack House Density",
    "credit_density": "Credit Density",
    "road_density": "Road Density",
    "cropping_intensity_pct": "Cropping Intensity"
}

records = []

for k in [4, 5, 6]:

    w = KNN.from_dataframe(points, k=k)
    w = w.symmetrize()
    w.transform = "R"

    for col, label in variables_global.items():

        np.random.seed(42)

        mi = Moran(
            points[col].values,
            w,
            permutations=9999
        )

        p_upper = (
            np.sum(mi.sim >= mi.I) + 1
        ) / 10000

        p_lower = (
            np.sum(mi.sim <= mi.I) + 1
        ) / 10000

        p_two = min(
            1, 2 * min(p_upper, p_lower)
        )

        records.append({
            "Spatial Weights": f"KNN-{k}",
            "Variable": label,
            "Moran I": mi.I,
            "Permutation p-value": p_two
        })

# Add existing Queen results
for _, row in queen_results.iterrows():

    records.append({
        "Spatial Weights": "Queen",
        "Variable": row["Variable"],
        "Moran I": row["Moran I"],
        "Permutation p-value": row["Permutation p-value"]
    })

comparison = pd.DataFrame(records)

# Consistent correction across all 28 tests
comparison["Adjusted p-value"] = multipletests(
    comparison["Permutation p-value"],
    method="fdr_bh"
)[1]

comparison["Significant"] = np.where(
    comparison["Adjusted p-value"] < 0.05,
    "Yes",
    "No"
)

display(comparison.round(4))

comparison.to_excel(
    "results/Spatial_Weights_Robustness.xlsx",
    index=False
)


# In[ ]:


from esda.moran import Moran_Local
import numpy as np
import pandas as pd

diagnostics = []

for col, label in {
    "index": "Market Access",
    "hort": "Horticultural Clusters",
    "cropping_intensity_pct": "Cropping Intensity"
}.items():

    local = Moran_Local(
        spatial_data[col].values,
        w_queen,
        permutations=9999,
        seed=42,
        n_jobs=1,
        keep_simulations=True
    )

    variation = np.ptp(local.sim, axis=0)

    for i in range(len(spatial_data)):

        if np.isclose(variation[i], 0, atol=1e-12):

            diagnostics.append({
                "District": spatial_data.iloc[i]["district"],
                "Indicator": label,
                "Permutation Range": variation[i]
            })

if diagnostics:
    display(pd.DataFrame(diagnostics))
else:
    print("No zero-variance permutation distributions detected.")


# In[ ]:


affected_districts = pd.DataFrame(
    diagnostics
)["District"].tolist()

print("Mean horticultural cluster count:", df["hort"].mean())

display(
    df.loc[
        df["district"].isin(affected_districts),
        ["district", "zone", "hort"]
    ]
)


# In[ ]:


diagnostic_df = pd.DataFrame(diagnostics)

diagnostic_df.to_excel(
    "results/LISA_Zero_Variance_Diagnostics.xlsx",
    index=False
)

queen_lisa["Diagnostic"] = "Regular permutation distribution"

mask = (
    queen_lisa["District"].isin(affected_districts)
    &
    (queen_lisa["Indicator"] == "Horticultural Clusters")
)

queen_lisa.loc[
    mask, "Diagnostic"
] = "Degenerate permutation distribution"

queen_lisa.loc[
    mask, "Cluster"
] = "Not testable"

queen_lisa.to_excel(
    "results/Queen_LISA_Validated_Results.xlsx",
    index=False
)

display(
    pd.crosstab(
        queen_lisa["Indicator"],
        queen_lisa["Cluster"]
    )
)


# In[ ]:


get_ipython().run_line_magic('matplotlib', 'inline')

import matplotlib.pyplot as plt
import geopandas as gpd

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.weight"] = "bold"
plt.rcParams["font.size"] = 14

map_data = maharashtra.to_crs("EPSG:32643")

variables = [
    ("index", "Market Access Index", "YlGnBu"),
    ("hort", "Horticultural Clusters", "YlGn"),
    ("cropping_intensity_pct", "Cropping Intensity (%)", "YlOrRd"),
    ("pack_density", "Pack House Density", "Purples")
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(17, 15)
)

panels = ["(a)", "(b)", "(c)", "(d)"]

for ax, (col, title, cmap), panel in zip(
    axes.flatten(), variables, panels
):

    options = {}

    if col == "index":
        options = {"vmin": 0, "vmax": 100}

    map_data.plot(
        column=col,
        cmap=cmap,
        edgecolor="black",
        linewidth=0.5,
        legend=True,
        legend_kwds={
            "orientation": "horizontal",
            "shrink": 0.70,
            "pad": 0.02
        },
        ax=ax,
        **options
    )

    ax.set_title(
        f"{panel} {title}",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_axis_off()

plt.tight_layout()

plt.savefig(
    "results/Comparative_Thematic_Maps.png",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

plt.savefig(
    "results/Comparative_Thematic_Maps.pdf",
    bbox_inches="tight"
)

plt.show()


# In[ ]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import os

# =====================================================
# 1. CONFIGURATION
# =====================================================

gdf = maharashtra.copy()

district_col = "district"
market_col = "index"
hort_col = "hort"
crop_col = "cropping_intensity_pct"
pack_col = "pack_density"

reference_year = "Enter actual data year"
data_source = "Enter actual data sources"

pack_unit = "Pack houses per 1,000 km²"

horticulture_type = "count"

n_classes = 5

# Create output folder
os.makedirs("results", exist_ok=True)

# =====================================================
# 2. CHECK DATA AND PREPARE PROJECTION
# =====================================================

required_columns = [
    district_col,
    market_col,
    hort_col,
    crop_col,
    pack_col
]

missing_columns = [
    c for c in required_columns if c not in gdf.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if gdf.crs is None:
    raise ValueError(
        "The GeoDataFrame has no defined CRS."
    )

# Lambert Conformal Conic centred on Maharashtra
# Projected coordinates are in metres
gdf = gdf.to_crs(
    "+proj=lcc +lat_1=16 +lat_2=22 "
    "+lat_0=19 +lon_0=76 "
    "+datum=WGS84 +units=m +no_defs"
)

for col in [market_col, crop_col, pack_col]:
    gdf[col] = pd.to_numeric(
        gdf[col], errors="coerce"
    )

if horticulture_type == "count":
    gdf[hort_col] = pd.to_numeric(
        gdf[hort_col], errors="coerce"
    )

# =====================================================
# 3. FIGURE SETTINGS
# =====================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "figure.facecolor": "white"
})

fig, axes = plt.subplots(
    2, 2,
    figsize=(18, 16)
)

axes = axes.flatten()

# Missing-data appearance
missing_style = {
    "color": "#D9D9D9",
    "edgecolor": "#555555",
    "hatch": "///"
}

# =====================================================
# 4. NORTH ARROW
# =====================================================

def add_north_arrow(ax):

    ax.annotate(
        "N",
        xy=(0.94, 0.94),
        xytext=(0.94, 0.83),
        xycoords="axes fraction",
        arrowprops=dict(
            facecolor="black",
            edgecolor="black",
            width=3,
            headwidth=12
        ),
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold"
    )

# =====================================================
# 5. SCALE BAR
# =====================================================

def add_scale_bar(ax, length_km=100):

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    x = xmin + (xmax - xmin) * 0.05
    y = ymin + (ymax - ymin) * 0.055

    length = length_km * 1000

    ax.plot(
        [x, x + length],
        [y, y],
        color="black",
        linewidth=3
    )

    for distance in [0, length / 2, length]:

        ax.plot(
            [x + distance, x + distance],
            [y - 4000, y + 4000],
            color="black",
            linewidth=1.5
        )

    ax.text(x, y - 16000, "0",
            ha="center", fontsize=8)

    ax.text(x + length / 2, y - 16000,
            str(length_km // 2),
            ha="center", fontsize=8)

    ax.text(x + length, y - 16000,
            f"{length_km} km",
            ha="center", fontsize=8)

# =====================================================
# 6. DISTRICT ABBREVIATIONS
# =====================================================

district_abbreviations = {
    "Ahmednagar": "AHN",
    "Ahilyanagar": "AHN",
    "Akola": "AKL",
    "Amravati": "AMR",
    "Aurangabad": "CSN",
    "Chhatrapati Sambhajinagar": "CSN",
    "Beed": "BED",
    "Bhandara": "BHN",
    "Buldhana": "BLD",
    "Chandrapur": "CHD",
    "Dhule": "DHL",
    "Gadchiroli": "GAD",
    "Gondia": "GON",
    "Hingoli": "HNG",
    "Jalgaon": "JLG",
    "Jalna": "JLN",
    "Kolhapur": "KOL",
    "Latur": "LAT",
    "Mumbai": "MUM",
    "Mumbai City": "MUM",
    "Mumbai Suburban": "MSB",
    "Nagpur": "NGP",
    "Nanded": "NND",
    "Nandurbar": "NDB",
    "Nashik": "NSK",
    "Nasik": "NSK",
    "Osmanabad": "DHR",
    "Dharashiv": "DHR",
    "Palghar": "PLG",
    "Parbhani": "PBN",
    "Pune": "PUN",
    "Raigad": "RGD",
    "Ratnagiri": "RTG",
    "Sangli": "SGL",
    "Satara": "STR",
    "Sindhudurg": "SND",
    "Solapur": "SLP",
    "Thane": "THN",
    "Wardha": "WRD",
    "Washim": "WSH",
    "Yavatmal": "YVT"
}

abbr_lookup = {
    k.strip().lower(): v
    for k, v in district_abbreviations.items()
}

def add_district_labels(ax):

    for _, row in gdf.iterrows():

        point = row.geometry.representative_point()

        name = str(row[district_col])

        label = abbr_lookup.get(
            name.strip().lower(),
            name
        )

        ax.text(
            point.x,
            point.y,
            label,
            fontsize=7,
            ha="center",
            va="center",
            color="black",
            fontweight="medium",
            bbox=dict(
                facecolor="white",
                alpha=0.55,
                edgecolor="none",
                pad=0.5
            )
        )

# =====================================================
# 7. DISCRETE CLASSIFICATION FUNCTION
# =====================================================

def plot_discrete(
    ax, column, title, cmap_name,
    legend_title, separate_zero=False
):

    data = gdf.copy()
    values = data[column]

    valid = values.dropna()

    if separate_zero:
        valid = valid[valid != 0]

    categories = pd.Series(
        np.nan,
        index=data.index,
        dtype=object
    )

    handles = []

    if separate_zero:

        categories.loc[values == 0] = "Zero"

        handles.append(
            mpatches.Patch(
                facecolor="white",
                edgecolor="black",
                label="0"
            )
        )

    if not valid.empty:

        # Quantile classification, with duplicate
        # boundaries removed
        breaks = np.unique(
            np.quantile(
                valid,
                np.linspace(0, 1, n_classes + 1)
            )
        )

        if len(breaks) == 1:

            categories.loc[valid.index] = "Class 1"

            class_labels = ["Class 1"]
            labels = [f"{breaks[0]:.3g}"]

        else:

            class_labels = [
                f"Class {i+1}"
                for i in range(len(breaks)-1)
            ]

            labels = [
                f"{breaks[i]:.3g} – {breaks[i+1]:.3g}"
                for i in range(len(breaks)-1)
            ]

            categories.loc[valid.index] = pd.cut(
                valid,
                bins=breaks,
                labels=class_labels,
                include_lowest=True
            ).astype(object)

        cmap = plt.get_cmap(cmap_name)

        colours = cmap(
            np.linspace(
                0.28, 0.95, len(class_labels)
            )
        )

        for category, label, colour in zip(
            class_labels, labels, colours
        ):

            subset = data[categories == category]

            subset.plot(
                ax=ax,
                color=colour,
                edgecolor="#444444",
                linewidth=0.5
            )

            handles.append(
                mpatches.Patch(
                    facecolor=colour,
                    edgecolor="#444444",
                    label=label
                )
            )

    if separate_zero and (values == 0).any():

        data[values == 0].plot(
            ax=ax,
            color="white",
            edgecolor="#444444",
            linewidth=0.5
        )

    missing = data[values.isna()]

    if not missing.empty:

        missing.plot(
            ax=ax,
            **missing_style
        )

        handles.append(
            mpatches.Patch(
                facecolor="#D9D9D9",
                edgecolor="#555555",
                hatch="///",
                label="No data"
            )
        )

    ax.set_title(title, loc="left")

    ax.legend(
        handles=handles,
        title=legend_title,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=3,
        frameon=False,
        fontsize=9
    )

# =====================================================
# 8. HORTICULTURAL CLUSTERS
# =====================================================

def plot_horticulture(ax):

    values = gdf[hort_col]

    unique_values = list(
        values.dropna().unique()
    )

    if horticulture_type == "count":

        unique_values = sorted(unique_values)
        cmap = plt.get_cmap("YlGn")

    else:

        unique_values = sorted(
            unique_values, key=str
        )

        cmap = plt.get_cmap("tab20")

    colours = cmap(
        np.linspace(
            0.15, 0.95,
            max(1, len(unique_values))
        )
    )

    handles = []

    for value, colour in zip(
        unique_values, colours
    ):

        if horticulture_type == "count" and value == 0:
            colour = "white"

        gdf[values == value].plot(
            ax=ax,
            color=colour,
            edgecolor="#444444",
            linewidth=0.5
        )

        handles.append(
            mpatches.Patch(
                facecolor=colour,
                edgecolor="#444444",
                label=str(value)
            )
        )

    if values.isna().any():

        gdf[values.isna()].plot(
            ax=ax,
            **missing_style
        )

        handles.append(
            mpatches.Patch(
                facecolor="#D9D9D9",
                edgecolor="#555555",
                hatch="///",
                label="No data"
            )
        )

    if horticulture_type == "count":

        title = "Number of horticultural clusters"

    else:

        title = "Horticultural cluster category"

    ax.set_title(
        "(b) Horticultural Clusters",
        loc="left"
    )

    ax.legend(
        handles=handles,
        title=title,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=5,
        frameon=False,
        fontsize=9
    )

# =====================================================
# 9. GENERATE FOUR MAPS
# =====================================================

# Map A: Market access
plot_discrete(
    axes[0],
    market_col,
    "(a) Market Access Index",
    "YlGnBu",
    "Market Access Index"
)

# Map B: Horticultural clusters
plot_horticulture(axes[1])

# Map C: Cropping intensity
plot_discrete(
    axes[2],
    crop_col,
    "(c) Cropping Intensity (%)",
    "YlOrRd",
    "Cropping intensity (%)"
)

# Map D: Pack house density
plot_discrete(
    axes[3],
    pack_col,
    "(d) Pack House Density",
    "Purples",
    pack_unit,
    separate_zero=True
)

# =====================================================
# 10. COMMON CARTOGRAPHIC ELEMENTS
# =====================================================

xmin, ymin, xmax, ymax = gdf.total_bounds

for ax in axes:

    ax.set_xlim(
        xmin - 40000,
        xmax + 40000
    )

    ax.set_ylim(
        ymin - 60000,
        ymax + 40000
    )

    ax.set_aspect("equal")

    add_north_arrow(ax)
    add_scale_bar(ax, length_km=100)
    add_district_labels(ax)

    ax.set_axis_off()

# =====================================================
# 11. FIGURE TITLE AND DATA SOURCES
# =====================================================

fig.suptitle(
    "Spatial Distribution of Agricultural and Market "
    "Infrastructure Indicators in Maharashtra",
    fontsize=20,
    fontweight="bold",
    y=0.97
)

fig.text(
    0.5,
    0.025,
    f"Data reference year: {reference_year}\n"
    f"Source: {data_source}\n"
    "Classification: Quantiles for continuous indicators; "
    "discrete classes for horticultural clusters. "
    "Hatching indicates missing data.",
    ha="center",
    fontsize=10
)

plt.tight_layout(
    rect=[0.02, 0.08, 0.98, 0.94],
    h_pad=4
)

# =====================================================
# 12. EXPORT PUBLICATION-QUALITY FIGURES
# =====================================================

plt.savefig(
    "results/Maharashtra_Comparative_Maps.png",
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    "results/Maharashtra_Comparative_Maps.pdf",
    bbox_inches="tight"
)

plt.savefig(
    "results/Maharashtra_Comparative_Maps.tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)

plt.show()

print("All maps generated successfully.")
print("Check the results folder.")


# In[ ]:


print(maharashtra.columns.tolist())


# In[ ]:


gdf = maharashtra.copy()

district_col = "district"
market_col = "index"
hort_col = "hort"
crop_col = "cropping_intensity_pct"
pack_col = "pack_density"

reference_year = "Enter actual data year"
data_source = "Enter actual data sources"

pack_unit = "Pack houses per 1,000 km²"

horticulture_type = "count"

n_classes = 5


# In[ ]:


print(maharashtra[
    ["district", "area_000_km2",
     "pack_houses", "pack_density"]
].head(10))


# In[ ]:


gdf = maharashtra.copy()

district_col = "district"
market_col = "index"
hort_col = "hort"
crop_col = "cropping_intensity_pct"
pack_col = "pack_density"

reference_year = "Enter actual data year"
data_source = "Enter actual data sources"

pack_unit = "Pack houses per 1,000 km²"

horticulture_type = "count"

n_classes = 5


# In[ ]:


code = In[30]

assert "1. CONFIGURATION" in code, \
    "Cell 30 is not the original mapping code."

code = code.replace(
    '"market_access_index"', '"index"'
).replace(
    '"horticultural_clusters"', '"hort"'
).replace(
    '"cropping_intensity"', '"cropping_intensity_pct"'
).replace(
    '"pack_house_density"', '"pack_density"'
).replace(
    '"Pack house density (unit to be confirmed)"',
    '"Pack houses per 1,000 km²"'
)

get_ipython().set_next_input(code, replace=False)


# In[ ]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import os

# =====================================================
# 1. CONFIGURATION
# =====================================================

gdf = maharashtra.copy()

district_col = "district"
market_col = "index"
hort_col = "hort"
crop_col = "cropping_intensity_pct"
pack_col = "pack_density"

# Replace with confirmed data years and sources
reference_year = "Enter reference year"
data_source = "Enter actual data sources"

# Replace with the actual calculation unit
pack_unit = "Pack houses per 1,000 km²"

# Choose "count" or "categorical"
horticulture_type = "count"

# Number of classes for continuous variables
n_classes = 5

# Create output folder
os.makedirs("results", exist_ok=True)

# =====================================================
# 2. CHECK DATA AND PREPARE PROJECTION
# =====================================================

required_columns = [
    district_col,
    market_col,
    hort_col,
    crop_col,
    pack_col
]

missing_columns = [
    c for c in required_columns if c not in gdf.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if gdf.crs is None:
    raise ValueError(
        "The GeoDataFrame has no defined CRS."
    )

# Lambert Conformal Conic centred on Maharashtra
# Projected coordinates are in metres
gdf = gdf.to_crs(
    "+proj=lcc +lat_1=16 +lat_2=22 "
    "+lat_0=19 +lon_0=76 "
    "+datum=WGS84 +units=m +no_defs"
)

for col in [market_col, crop_col, pack_col]:
    gdf[col] = pd.to_numeric(
        gdf[col], errors="coerce"
    )

if horticulture_type == "count":
    gdf[hort_col] = pd.to_numeric(
        gdf[hort_col], errors="coerce"
    )

# =====================================================
# 3. FIGURE SETTINGS
# =====================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "figure.facecolor": "white"
})

fig, axes = plt.subplots(
    2, 2,
    figsize=(18, 16)
)

axes = axes.flatten()

# Missing-data appearance
missing_style = {
    "color": "#D9D9D9",
    "edgecolor": "#555555",
    "hatch": "///"
}

# =====================================================
# 4. NORTH ARROW
# =====================================================

def add_north_arrow(ax):

    ax.annotate(
        "N",
        xy=(0.94, 0.94),
        xytext=(0.94, 0.83),
        xycoords="axes fraction",
        arrowprops=dict(
            facecolor="black",
            edgecolor="black",
            width=3,
            headwidth=12
        ),
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold"
    )

# =====================================================
# 5. SCALE BAR
# =====================================================

def add_scale_bar(ax, length_km=100):

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    x = xmin + (xmax - xmin) * 0.05
    y = ymin + (ymax - ymin) * 0.055

    length = length_km * 1000

    ax.plot(
        [x, x + length],
        [y, y],
        color="black",
        linewidth=3
    )

    for distance in [0, length / 2, length]:

        ax.plot(
            [x + distance, x + distance],
            [y - 4000, y + 4000],
            color="black",
            linewidth=1.5
        )

    ax.text(x, y - 16000, "0",
            ha="center", fontsize=8)

    ax.text(x + length / 2, y - 16000,
            str(length_km // 2),
            ha="center", fontsize=8)

    ax.text(x + length, y - 16000,
            f"{length_km} km",
            ha="center", fontsize=8)

# =====================================================
# 6. DISTRICT ABBREVIATIONS
# =====================================================

district_abbreviations = {
    "Ahmednagar": "AHN",
    "Ahilyanagar": "AHN",
    "Akola": "AKL",
    "Amravati": "AMR",
    "Aurangabad": "CSN",
    "Chhatrapati Sambhajinagar": "CSN",
    "Beed": "BED",
    "Bhandara": "BHN",
    "Buldhana": "BLD",
    "Chandrapur": "CHD",
    "Dhule": "DHL",
    "Gadchiroli": "GAD",
    "Gondia": "GON",
    "Hingoli": "HNG",
    "Jalgaon": "JLG",
    "Jalna": "JLN",
    "Kolhapur": "KOL",
    "Latur": "LAT",
    "Mumbai": "MUM",
    "Mumbai City": "MUM",
    "Mumbai Suburban": "MSB",
    "Nagpur": "NGP",
    "Nanded": "NND",
    "Nandurbar": "NDB",
    "Nashik": "NSK",
    "Nasik": "NSK",
    "Osmanabad": "DHR",
    "Dharashiv": "DHR",
    "Palghar": "PLG",
    "Parbhani": "PBN",
    "Pune": "PUN",
    "Raigad": "RGD",
    "Ratnagiri": "RTG",
    "Sangli": "SGL",
    "Satara": "STR",
    "Sindhudurg": "SND",
    "Solapur": "SLP",
    "Thane": "THN",
    "Wardha": "WRD",
    "Washim": "WSH",
    "Yavatmal": "YVT"
}

abbr_lookup = {
    k.strip().lower(): v
    for k, v in district_abbreviations.items()
}

def add_district_labels(ax):

    for _, row in gdf.iterrows():

        point = row.geometry.representative_point()

        name = str(row[district_col])

        label = abbr_lookup.get(
            name.strip().lower(),
            name
        )

        ax.text(
            point.x,
            point.y,
            label,
            fontsize=7,
            ha="center",
            va="center",
            color="black",
            fontweight="medium",
            bbox=dict(
                facecolor="white",
                alpha=0.55,
                edgecolor="none",
                pad=0.5
            )
        )

# =====================================================
# 7. DISCRETE CLASSIFICATION FUNCTION
# =====================================================

def plot_discrete(
    ax, column, title, cmap_name,
    legend_title, separate_zero=False
):

    data = gdf.copy()
    values = data[column]

    valid = values.dropna()

    if separate_zero:
        valid = valid[valid != 0]

    categories = pd.Series(
        np.nan,
        index=data.index,
        dtype=object
    )

    handles = []

    if separate_zero:

        categories.loc[values == 0] = "Zero"

        handles.append(
            mpatches.Patch(
                facecolor="white",
                edgecolor="black",
                label="0"
            )
        )

    if not valid.empty:

        # Quantile classification, with duplicate
        # boundaries removed
        breaks = np.unique(
            np.quantile(
                valid,
                np.linspace(0, 1, n_classes + 1)
            )
        )

        if len(breaks) == 1:

            categories.loc[valid.index] = "Class 1"

            class_labels = ["Class 1"]
            labels = [f"{breaks[0]:.3g}"]

        else:

            class_labels = [
                f"Class {i+1}"
                for i in range(len(breaks)-1)
            ]

            labels = [
                f"{breaks[i]:.3g} – {breaks[i+1]:.3g}"
                for i in range(len(breaks)-1)
            ]

            categories.loc[valid.index] = pd.cut(
                valid,
                bins=breaks,
                labels=class_labels,
                include_lowest=True
            ).astype(object)

        cmap = plt.get_cmap(cmap_name)

        colours = cmap(
            np.linspace(
                0.28, 0.95, len(class_labels)
            )
        )

        for category, label, colour in zip(
            class_labels, labels, colours
        ):

            subset = data[categories == category]

            subset.plot(
                ax=ax,
                color=colour,
                edgecolor="#444444",
                linewidth=0.5
            )

            handles.append(
                mpatches.Patch(
                    facecolor=colour,
                    edgecolor="#444444",
                    label=label
                )
            )

    if separate_zero and (values == 0).any():

        data[values == 0].plot(
            ax=ax,
            color="white",
            edgecolor="#444444",
            linewidth=0.5
        )

    missing = data[values.isna()]

    if not missing.empty:

        missing.plot(
            ax=ax,
            **missing_style
        )

        handles.append(
            mpatches.Patch(
                facecolor="#D9D9D9",
                edgecolor="#555555",
                hatch="///",
                label="No data"
            )
        )

    ax.set_title(title, loc="left")

    ax.legend(
        handles=handles,
        title=legend_title,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=3,
        frameon=False,
        fontsize=9
    )

# =====================================================
# 8. HORTICULTURAL CLUSTERS
# =====================================================

def plot_horticulture(ax):

    values = gdf[hort_col]

    unique_values = list(
        values.dropna().unique()
    )

    if horticulture_type == "count":

        unique_values = sorted(unique_values)
        cmap = plt.get_cmap("YlGn")

    else:

        unique_values = sorted(
            unique_values, key=str
        )

        cmap = plt.get_cmap("tab20")

    colours = cmap(
        np.linspace(
            0.15, 0.95,
            max(1, len(unique_values))
        )
    )

    handles = []

    for value, colour in zip(
        unique_values, colours
    ):

        if horticulture_type == "count" and value == 0:
            colour = "white"

        gdf[values == value].plot(
            ax=ax,
            color=colour,
            edgecolor="#444444",
            linewidth=0.5
        )

        handles.append(
            mpatches.Patch(
                facecolor=colour,
                edgecolor="#444444",
                label=str(value)
            )
        )

    if values.isna().any():

        gdf[values.isna()].plot(
            ax=ax,
            **missing_style
        )

        handles.append(
            mpatches.Patch(
                facecolor="#D9D9D9",
                edgecolor="#555555",
                hatch="///",
                label="No data"
            )
        )

    if horticulture_type == "count":

        title = "Number of horticultural clusters"

    else:

        title = "Horticultural cluster category"

    ax.set_title(
        "(b) Horticultural Clusters",
        loc="left"
    )

    ax.legend(
        handles=handles,
        title=title,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=5,
        frameon=False,
        fontsize=9
    )

# =====================================================
# 9. GENERATE FOUR MAPS
# =====================================================

# Map A: Market access
plot_discrete(
    axes[0],
    market_col,
    "(a) Market Access Index",
    "YlGnBu",
    "Market Access Index"
)

# Map B: Horticultural clusters
plot_horticulture(axes[1])

# Map C: Cropping intensity
plot_discrete(
    axes[2],
    crop_col,
    "(c) Cropping Intensity (%)",
    "YlOrRd",
    "Cropping intensity (%)"
)

# Map D: Pack house density
plot_discrete(
    axes[3],
    pack_col,
    "(d) Pack House Density",
    "Purples",
    pack_unit,
    separate_zero=True
)

# =====================================================
# 10. COMMON CARTOGRAPHIC ELEMENTS
# =====================================================

xmin, ymin, xmax, ymax = gdf.total_bounds

for ax in axes:

    ax.set_xlim(
        xmin - 40000,
        xmax + 40000
    )

    ax.set_ylim(
        ymin - 60000,
        ymax + 40000
    )

    ax.set_aspect("equal")

    add_north_arrow(ax)
    add_scale_bar(ax, length_km=100)
    add_district_labels(ax)

    ax.set_axis_off()

# =====================================================
# 11. FIGURE TITLE AND DATA SOURCES
# =====================================================

fig.suptitle(
    "Spatial Distribution of Agricultural and Market "
    "Infrastructure Indicators in Maharashtra",
    fontsize=20,
    fontweight="bold",
    y=0.97
)

fig.text(
    0.5,
    0.025,
    f"Data reference year: {reference_year}\n"
    f"Source: {data_source}\n"
    "Classification: Quantiles for continuous indicators; "
    "discrete classes for horticultural clusters. "
    "Hatching indicates missing data.",
    ha="center",
    fontsize=10
)

plt.tight_layout(
    rect=[0.02, 0.08, 0.98, 0.94],
    h_pad=4
)

# =====================================================
# 12. EXPORT PUBLICATION-QUALITY FIGURES
# =====================================================

plt.savefig(
    "results/Maharashtra_Comparative_Maps.png",
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    "results/Maharashtra_Comparative_Maps.pdf",
    bbox_inches="tight"
)

plt.savefig(
    "results/Maharashtra_Comparative_Maps.tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)

plt.show()

print("All maps generated successfully.")
print("Check the results folder.")


# In[ ]:


import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Polygon
import pandas as pd
import os

# ==========================================
# 1. PREPARE MAP DATA
# ==========================================

gdf = maharashtra.copy()

gdf = gdf.to_crs(
    "+proj=lcc +lat_1=16 +lat_2=22 "
    "+lat_0=19 +lon_0=76 "
    "+datum=WGS84 +units=m +no_defs"
)

gdf["index"] = pd.to_numeric(
    gdf["index"], errors="coerce"
)

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = [
    "Times New Roman", "DejaVu Serif"
]

fig, ax = plt.subplots(figsize=(14, 12))

# ==========================================
# 2. MARKET ACCESS INDEX MAP
# ==========================================

gdf.plot(
    column="index",
    cmap="YlGnBu",
    vmin=0,
    vmax=100,
    linewidth=0.7,
    edgecolor="black",
    legend=True,
    legend_kwds={
        "label": "Market Access Index (0–100)",
        "orientation": "horizontal",
        "shrink": 0.85,
        "pad": 0.04
    },
    missing_kwds={
        "color": "lightgrey",
        "hatch": "///",
        "label": "No data"
    },
    ax=ax
)

# ==========================================
# 3. LARGER DISTRICT LABELS
# ==========================================

for _, row in gdf.iterrows():

    point = row.geometry.representative_point()
    label = str(row["district"])

    # Split unusually long district names
    if label == "Chhatrapati Sambhajinagar":
        label = "Chhatrapati\nSambhajinagar"

    ax.text(
        point.x,
        point.y,
        label,
        fontsize=13,
        fontweight="bold",
        fontfamily="serif",
        ha="center",
        va="center",
        color="black",
        zorder=5,
        path_effects=[
            pe.withStroke(
                linewidth=2.5,
                foreground="white"
            )
        ]
    )

# ==========================================
# 4. PROFESSIONAL NORTH ARROW
# ==========================================

x = 0.95
y = 0.86
width = 0.018
height = 0.09

left_arrow = Polygon(
    [
        (x, y + height),
        (x - width, y),
        (x, y + height * 0.23)
    ],
    transform=ax.transAxes,
    facecolor="black",
    edgecolor="black",
    linewidth=1.2,
    zorder=10
)

right_arrow = Polygon(
    [
        (x, y + height),
        (x + width, y),
        (x, y + height * 0.23)
    ],
    transform=ax.transAxes,
    facecolor="white",
    edgecolor="black",
    linewidth=1.2,
    zorder=10
)

ax.add_patch(left_arrow)
ax.add_patch(right_arrow)

ax.text(
    x,
    y + height + 0.015,
    "N",
    transform=ax.transAxes,
    fontsize=20,
    fontweight="bold",
    ha="center",
    va="bottom"
)

# ==========================================
# 5. MAP EXTENT
# ==========================================

xmin, ymin, xmax, ymax = gdf.total_bounds

ax.set_xlim(xmin - 40000, xmax + 40000)
ax.set_ylim(ymin - 50000, ymax + 50000)

ax.set_aspect("equal")

# ==========================================
# 6. IMPROVED SCALE BAR
# ==========================================

xmin, xmax = ax.get_xlim()
ymin, ymax = ax.get_ylim()

# Position in the empty southeastern area
sx = xmin + 0.72 * (xmax - xmin)
sy = ymin + 0.12 * (ymax - ymin)

length = 100000  # 100 km

# First 50 km
ax.plot(
    [sx, sx + length / 2],
    [sy, sy],
    color="black",
    linewidth=6
)

# Second 50 km
ax.plot(
    [sx + length / 2, sx + length],
    [sy, sy],
    color="black",
    linewidth=6
)

ax.plot(
    [sx + length / 2, sx + length],
    [sy, sy],
    color="white",
    linewidth=3
)

# Scale ticks and labels
for distance, label in [
    (0, "0"),
    (50000, "50"),
    (100000, "100 km")
]:

    ax.plot(
        [sx + distance, sx + distance],
        [sy - 3500, sy + 3500],
        color="black",
        linewidth=1.5
    )

    ax.text(
        sx + distance,
        sy - 16000,
        label,
        ha="center",
        fontsize=11,
        fontweight="bold"
    )

# ==========================================
# 7. FINAL LAYOUT
# ==========================================

ax.set_axis_off()

plt.tight_layout()

# ==========================================
# 8. EXPORT
# ==========================================

os.makedirs("results", exist_ok=True)

plt.savefig(
    "results/Market_Access_Index_Improved.png",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

plt.savefig(
    "results/Market_Access_Index_Improved.pdf",
    bbox_inches="tight"
)

plt.savefig(
    "results/Market_Access_Index_Improved.tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)

plt.show()

print("Improved map saved successfully.")


# In[ ]:


import numpy as np
import pandas as pd

from libpysal.weights import Queen
from esda.moran import Moran, Moran_Local

variables = {
    "Market Access": "index",
    "Horticultural Clusters": "hort",
    "Cropping Intensity": "cropping_intensity_pct"
}

for name, col in variables.items():

    gdf = maharashtra.copy()

    gdf[col] = pd.to_numeric(
        gdf[col], errors="coerce"
    )

    gdf = gdf.dropna(
        subset=[col, "geometry"]
    ).reset_index(drop=True)

    if gdf[col].nunique() < 2:
        print(name, ": No variation")
        continue

    w = Queen.from_dataframe(
        gdf,
        use_index=True
    )

    w.transform = "r"

    y = gdf[col].to_numpy()

    np.random.seed(42)

    global_moran = Moran(
        y, w, permutations=9999
    )

    lisa = Moran_Local(
        y,
        w,
        permutations=9999,
        seed=42
    )

    p = lisa.p_sim.copy()

    # Exclude districts without neighbours
    p[w.islands] = np.nan

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    print("Number of districts:", len(gdf))
    print("Neighbourless districts:", w.islands)
    print("Connected components:", w.n_components)

    print("Global Moran's I:",
          round(global_moran.I, 4))

    print("Global p-value:",
          round(global_moran.p_sim, 4))

    print("Minimum local p-value:",
          np.nanmin(p))

    print("Significant at 0.01:",
          np.sum(p <= 0.01))

    print("Significant at 0.05:",
          np.sum(p <= 0.05))

    print("Significant at 0.10:",
          np.sum(p <= 0.10))

    results = pd.DataFrame({
        "District": gdf["district"],
        "Value": y,
        "Local Moran I": lisa.Is,
        "Quadrant": lisa.q,
        "p_value": p
    })

    print(
        results.sort_values("p_value").head(10)
    )


# In[ ]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from libpysal.weights import Queen
from esda.moran import Moran_Local
import os

os.makedirs("results", exist_ok=True)

variables = {
    "(a) Market Access": "index",
    "(b) Horticultural Clusters": "hort",
    "(c) Cropping Intensity": "cropping_intensity_pct"
}

# LISA classification colours
colors = {
    "High-High": "#E31A1C",
    "Low-Low": "#2171B5",
    "High-Low": "#FDBF6F",
    "Low-High": "#6BAED6",
    "Not significant": "#D3D3D3",
    "Undefined": "#756BB1",
    "No data": "#FFFFFF"
}

quadrants = {
    1: "High-High",
    2: "Low-High",
    3: "Low-Low",
    4: "High-Low"
}

# Benjamini-Hochberg FDR correction
def fdr_bh(p_values):

    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p), np.nan)

    valid = np.isfinite(p)
    pv = p[valid]

    if len(pv) == 0:
        return adjusted

    order = np.argsort(pv)
    ranked = pv[order]

    q = ranked * len(pv) / np.arange(
        1, len(pv) + 1
    )

    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)

    restored = np.empty(len(pv))
    restored[order] = q

    adjusted[valid] = restored

    return adjusted


fig, axes = plt.subplots(
    2, 3, figsize=(22, 13)
)

all_results = []

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.titleweight": "bold"
})

# ==========================================
# LISA CALCULATIONS
# ==========================================

for j, (title, col) in enumerate(
    variables.items()
):

    full = maharashtra.copy().reset_index(drop=True)

    full[col] = pd.to_numeric(
        full[col], errors="coerce"
    )

    valid = (
        np.isfinite(full[col])
        & full.geometry.notna()
        & ~full.geometry.is_empty
    )

    gdf = full.loc[valid].copy()

    if gdf[col].nunique() < 2:
        print(title, ": Insufficient variation")
        continue

    gdf["original_row"] = gdf.index
    gdf = gdf.reset_index(drop=True)

    w = Queen.from_dataframe(
        gdf, use_index=True
    )

    w.transform = "r"

    y = gdf[col].to_numpy()

    lisa = Moran_Local(
        y,
        w,
        permutations=9999,
        seed=42,
        n_jobs=1,
        keep_simulations=True
    )

    # --------------------------------------
    # Remove unreliable local significance
    # --------------------------------------

    p = lisa.p_sim.copy()

    undefined = (
        ~np.isfinite(lisa.seI_sim)
        | np.isclose(lisa.seI_sim, 0)
        | ~np.isfinite(lisa.Is)
    )

    # Exclude districts without neighbours
    undefined[w.islands] = True

    p[undefined] = np.nan

    q = fdr_bh(p)

    gdf["Local_Moran_I"] = lisa.Is
    gdf["Quadrant"] = lisa.q
    gdf["p_value"] = p
    gdf["FDR_p_value"] = q
    gdf["Undefined"] = undefined

    # Unadjusted significance
    gdf["LISA_raw"] = "Not significant"

    # FDR-adjusted significance
    gdf["LISA_FDR"] = "Not significant"

    for i in range(len(gdf)):

        if undefined[i]:

            gdf.loc[i, "LISA_raw"] = "Undefined"
            gdf.loc[i, "LISA_FDR"] = "Undefined"

        else:

            if np.isfinite(p[i]) and p[i] <= 0.05:

                gdf.loc[i, "LISA_raw"] = quadrants[
                    lisa.q[i]
                ]

            if np.isfinite(q[i]) and q[i] <= 0.05:

                gdf.loc[i, "LISA_FDR"] = quadrants[
                    lisa.q[i]
                ]

    # Restore all districts to the maps
    full["LISA_raw"] = "No data"
    full["LISA_FDR"] = "No data"

    for _, row in gdf.iterrows():

        k = int(row["original_row"])

        full.loc[k, "LISA_raw"] = row["LISA_raw"]
        full.loc[k, "LISA_FDR"] = row["LISA_FDR"]

    # ======================================
    # MAP GENERATION
    # ======================================

    for r, cluster_col in enumerate(
        ["LISA_raw", "LISA_FDR"]
    ):

        ax = axes[r, j]

        for category, colour in colors.items():

            subset = full[
                full[cluster_col] == category
            ]

            if not subset.empty:

                subset.plot(
                    ax=ax,
                    color=colour,
                    edgecolor="black",
                    linewidth=0.5,
                    hatch="///" if category == "No data"
                    else None
                )

        significance = (
            "Unadjusted p ≤ 0.05"
            if r == 0
            else "FDR-adjusted p ≤ 0.05"
        )

        ax.set_title(
            f"{title}\n{significance}",
            fontsize=14
        )

        ax.set_axis_off()

    # Store district-level results
    gdf["Indicator"] = col

    all_results.append(
        gdf[[
            "district",
            "Indicator",
            col,
            "Local_Moran_I",
            "Quadrant",
            "p_value",
            "FDR_p_value",
            "Undefined",
            "LISA_raw",
            "LISA_FDR"
        ]].rename(columns={col: "Value"})
    )

    print("\n", title)
    print("Undefined districts:", undefined.sum())
    print("\nUnadjusted results:")
    print(gdf["LISA_raw"].value_counts())
    print("\nFDR-adjusted results:")
    print(gdf["LISA_FDR"].value_counts())

# ==========================================
# COMMON LEGEND
# ==========================================

handles = [
    mpatches.Patch(
        facecolor=colour,
        edgecolor="black",
        label=category,
        hatch="///" if category == "No data"
        else None
    )
    for category, colour in colors.items()
]

fig.legend(
    handles=handles,
    loc="lower center",
    ncol=7,
    frameon=False,
    fontsize=12
)

fig.suptitle(
    "Local Spatial Autocorrelation of Agricultural "
    "Indicators in Maharashtra",
    fontsize=20,
    fontweight="bold"
)

plt.tight_layout(
    rect=[0, 0.06, 1, 0.95]
)

plt.savefig(
    "results/Corrected_Queen_LISA_Maps.png",
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    "results/Corrected_Queen_LISA_Maps.pdf",
    bbox_inches="tight"
)

plt.show()

# Export statistical results
if all_results:

    results = pd.concat(
        all_results, ignore_index=True
    )

    results.to_csv(
        "results/Corrected_LISA_Results.csv",
        index=False
    )

print("LISA analysis completed successfully.")


# In[ ]:


import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

os.makedirs("results/Final_Figures", exist_ok=True)

lisa_results = pd.read_csv(
    "results/Corrected_LISA_Results.csv"
)

variables = {
    "(a) Market Access Index": "index",
    "(b) Horticultural Clusters": "hort",
    "(c) Cropping Intensity": "cropping_intensity_pct"
}

colors = {
    "High-High": "#E31A1C",
    "Low-Low": "#2171B5",
    "High-Low": "#FDBF6F",
    "Low-High": "#6BAED6",
    "Not significant": "#D3D3D3",
    "Undefined": "#756BB1",
    "No data": "#FFFFFF"
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 13,
    "axes.titleweight": "bold"
})

def export_lisa(cluster_col, filename):

    fig, axes = plt.subplots(
        1, 3, figsize=(18, 7)
    )

    for ax, (title, variable) in zip(
        axes, variables.items()
    ):

        subset = lisa_results[
            lisa_results["Indicator"] == variable
        ][["district", cluster_col]]

        gdf = maharashtra.copy()

        gdf = gdf.drop(
            columns=[cluster_col],
            errors="ignore"
        )

        gdf = gdf.merge(
            subset,
            on="district",
            how="left",
            validate="many_to_one"
        )

        gdf[cluster_col] = gdf[
            cluster_col
        ].fillna("No data")

        for category, colour in colors.items():

            area = gdf[
                gdf[cluster_col] == category
            ]

            if not area.empty:

                area.plot(
                    ax=ax,
                    color=colour,
                    edgecolor="#333333",
                    linewidth=0.6,
                    hatch="///" if category == "No data"
                    else None
                )

        ax.set_title(
            title,
            fontsize=16,
            loc="left"
        )

        ax.set_axis_off()

    handles = [
        mpatches.Patch(
            facecolor=colour,
            edgecolor="black",
            label=category,
            hatch="///" if category == "No data"
            else None
        )
        for category, colour in colors.items()
    ]

    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.03),
        ncol=7,
        fontsize=12,
        frameon=False
    )

    plt.tight_layout(
        rect=[0, 0.09, 1, 1]
    )

    folder = "results/Final_Figures"

    fig.savefig(
        f"{folder}/{filename}.png",
        dpi=600,
        bbox_inches="tight",
        facecolor="white"
    )

    fig.savefig(
        f"{folder}/{filename}.pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        f"{folder}/{filename}.tiff",
        dpi=600,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"}
    )

    plt.show()
    plt.close(fig)

    print(f"Exported: {filename}")


# Figure 1: FDR-adjusted LISA
export_lisa(
    "LISA_FDR",
    "Figure_01_FDR_Adjusted_LISA"
)

# Figure 2: Unadjusted LISA
export_lisa(
    "LISA_raw",
    "Figure_02_Unadjusted_LISA"
)

# Open the output folder in Windows
os.startfile(
    os.path.abspath("results/Final_Figures")
)


# In[ ]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from libpysal.weights import Queen, lag_spatial
from esda.moran import Moran
from matplotlib.lines import Line2D
import os

# ==========================================
# 1. CONFIGURATION
# ==========================================

os.makedirs("results/Final_Figures", exist_ok=True)

variables = {
    "(a) Market Access Index": "index",
    "(b) Horticultural Clusters": "hort",
    "(c) Cropping Intensity": "cropping_intensity_pct"
}

colors = {
    "High-High": "#E31A1C",
    "Low-Low": "#2171B5",
    "High-Low": "#FDBF6F",
    "Low-High": "#6BAED6",
    "On axis": "#808080"
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 13,
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11
})

fig, axes = plt.subplots(
    1, 3,
    figsize=(19, 7)
)

moran_results = []

# ==========================================
# 2. CALCULATE MORAN'S I
# ==========================================

for ax, (title, col) in zip(
    axes, variables.items()
):

    gdf = maharashtra.copy()

    gdf[col] = pd.to_numeric(
        gdf[col], errors="coerce"
    )

    valid = (
        np.isfinite(gdf[col])
        & gdf.geometry.notna()
        & ~gdf.geometry.is_empty
    )

    gdf = gdf.loc[valid].reset_index(drop=True)

    if gdf[col].nunique() < 2:
        ax.set_title(title + "\nInsufficient variation")
        continue

    # Queen contiguity weights
    w = Queen.from_dataframe(
        gdf,
        use_index=True
    )

    w.transform = "r"

    if w.islands:
        raise ValueError(
            f"{title}: Neighbourless districts detected."
        )

    y = gdf[col].to_numpy()

    # Global Moran's I
    np.random.seed(42)

    moran = Moran(
        y,
        w,
        permutations=9999
    )

    # Standardise indicator
    z = (y - y.mean()) / y.std(ddof=0)

    # Spatial lag
    wz = lag_spatial(w, z)

    # ======================================
    # 3. IDENTIFY QUADRANTS
    # ======================================

    cluster = np.full(
        len(z),
        "On axis",
        dtype=object
    )

    cluster[(z > 0) & (wz > 0)] = "High-High"
    cluster[(z < 0) & (wz < 0)] = "Low-Low"
    cluster[(z > 0) & (wz < 0)] = "High-Low"
    cluster[(z < 0) & (wz > 0)] = "Low-High"

    cluster[
        np.isclose(z, 0) | np.isclose(wz, 0)
    ] = "On axis"

    # ======================================
    # 4. SCATTERPLOT
    # ======================================

    for category, colour in colors.items():

        mask = cluster == category

        ax.scatter(
            z[mask],
            wz[mask],
            c=colour,
            s=95,
            edgecolor="black",
            linewidth=0.6,
            alpha=0.90,
            zorder=4
        )

    # Regression line
    slope, intercept = np.polyfit(z, wz, 1)

    x_line = np.linspace(
        z.min(), z.max(), 200
    )

    ax.plot(
        x_line,
        intercept + slope * x_line,
        color="black",
        linewidth=2.2,
        zorder=3
    )

    # Quadrant boundaries
    ax.axhline(
        0, color="grey",
        linestyle="--", linewidth=1
    )

    ax.axvline(
        0, color="grey",
        linestyle="--", linewidth=1
    )

    # ======================================
    # 5. QUADRANT LABELS
    # ======================================

    quadrant_labels = [
        (0.05, 0.95, "Low–High"),
        (0.95, 0.95, "High–High"),
        (0.05, 0.05, "Low–Low"),
        (0.95, 0.05, "High–Low")
    ]

    for x, yy, label in quadrant_labels:

        ax.text(
            x, yy,
            label,
            transform=ax.transAxes,
            ha="left" if x < 0.5 else "right",
            va="top" if yy > 0.5 else "bottom",
            fontsize=11,
            fontweight="bold",
            color="#555555"
        )

    # Statistical information
    ax.set_title(
        f"{title}\n"
        f"Moran's I = {moran.I:.4f}, "
        f"p = {moran.p_sim:.4f}"
    )

    ax.set_xlabel("Standardised indicator value")
    ax.set_ylabel("Spatially lagged value")

    ax.grid(
        alpha=0.15,
        linestyle=":"
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    moran_results.append({
        "Indicator": title,
        "Districts": len(gdf),
        "Morans_I": moran.I,
        "Expected_I": moran.EI,
        "Permutation_p": moran.p_sim,
        "Permutations": 9999,
        "Regression_slope": slope
    })

# ==========================================
# 6. COMMON LEGEND
# ==========================================

handles = [
    Line2D(
        [0], [0],
        marker="o",
        color="none",
        markerfacecolor=colour,
        markeredgecolor="black",
        markersize=9,
        label=category
    )
    for category, colour in colors.items()
]

fig.legend(
    handles=handles,
    loc="lower center",
    ncol=5,
    frameon=False,
    fontsize=12
)

plt.tight_layout(
    rect=[0, 0.08, 1, 1]
)

# ==========================================
# 7. EXPORT FIGURES
# ==========================================

folder = "results/Final_Figures"

fig.savefig(
    f"{folder}/Moran_Scatterplots.png",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    f"{folder}/Moran_Scatterplots.pdf",
    bbox_inches="tight"
)

fig.savefig(
    f"{folder}/Moran_Scatterplots.tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)

plt.show()

# Export statistical summary
results = pd.DataFrame(moran_results)

results.to_csv(
    f"{folder}/Moran_Scatterplot_Statistics.csv",
    index=False
)

display(results)

print("Moran scatterplots exported successfully.")


# In[ ]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import os

# ==========================================
# 1. SELECT VARIABLES
# ==========================================

variables = {
    "index": "Market Access Index",
    "hort": "Horticultural Clusters",
    "cropping_intensity_pct": "Cropping Intensity",
    "pack_density": "Pack House Density",
    "road_density": "Road Density",
    "credit_density": "Farm Credit Density",
    "bank_offices_per_100000": "Banking Availability",
    "income_per_capita_rs": "Per Capita Income",
    "distance": "Distance"
}

data = maharashtra[list(variables.keys())].copy()

data = data.apply(
    pd.to_numeric, errors="coerce"
).replace([np.inf, -np.inf], np.nan)

data = data.rename(columns=variables)

print("Missing values:")
print(data.isna().sum())

# ==========================================
# 2. SPEARMAN CORRELATION
# ==========================================

corr = data.corr(method="spearman")

n = len(data.columns)

p_values = pd.DataFrame(
    np.nan,
    index=data.columns,
    columns=data.columns
)

sample_sizes = p_values.copy()

for i in range(n):
    for j in range(n):

        x = data.iloc[:, i]
        y = data.iloc[:, j]

        valid = x.notna() & y.notna()

        sample_sizes.iloc[i, j] = valid.sum()

        if (
            valid.sum() >= 3
            and x[valid].nunique() > 1
            and y[valid].nunique() > 1
        ):
            rho, p = spearmanr(
                x[valid], y[valid]
            )

            p_values.iloc[i, j] = p

# ==========================================
# 3. HEATMAP SETTINGS
# ==========================================

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12
})

fig, ax = plt.subplots(figsize=(12, 10))

# Show lower triangle only
mask = np.triu(
    np.ones_like(corr, dtype=bool),
    k=1
)

matrix = np.ma.masked_where(
    mask | ~np.isfinite(corr.values),
    corr.values
)

cmap = plt.get_cmap("RdBu_r").copy()
cmap.set_bad("white")

im = ax.imshow(
    matrix,
    cmap=cmap,
    vmin=-1,
    vmax=1
)

# ==========================================
# 4. ADD CORRELATION VALUES
# ==========================================

for i in range(n):
    for j in range(i + 1):

        value = corr.iloc[i, j]

        if pd.isna(value):
            label = "NA"
            text_colour = "black"

        else:
            label = f"{value:.2f}"

            text_colour = (
                "white"
                if abs(value) >= 0.65
                else "black"
            )

        ax.text(
            j, i, label,
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color=text_colour
        )

# ==========================================
# 5. AXIS LABELS
# ==========================================

ax.set_xticks(range(n))
ax.set_yticks(range(n))

ax.set_xticklabels(
    corr.columns,
    rotation=45,
    ha="right",
    fontsize=12
)

ax.set_yticklabels(
    corr.index,
    fontsize=12
)

ax.set_xticks(
    np.arange(-0.5, n, 1),
    minor=True
)

ax.set_yticks(
    np.arange(-0.5, n, 1),
    minor=True
)

ax.grid(
    which="minor",
    color="white",
    linewidth=1.5
)

ax.tick_params(
    which="minor",
    bottom=False,
    left=False
)

ax.tick_params(length=0)

for spine in ax.spines.values():
    spine.set_visible(False)

# ==========================================
# 6. COLOUR BAR AND TITLE
# ==========================================

cbar = fig.colorbar(
    im,
    ax=ax,
    shrink=0.8,
    pad=0.03
)

cbar.set_label(
    "Spearman's rank correlation (ρ)",
    fontsize=13
)

ax.set_title(
    "Correlation Structure of Agricultural and\n"
    "Market Infrastructure Indicators in Maharashtra",
    fontsize=18,
    fontweight="bold",
    pad=20
)

plt.tight_layout()

# ==========================================
# 7. EXPORT PUBLICATION-QUALITY FIGURES
# ==========================================

folder = "results/Final_Figures"
os.makedirs(folder, exist_ok=True)

fig.savefig(
    f"{folder}/Spearman_Correlation_Heatmap.png",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    f"{folder}/Spearman_Correlation_Heatmap.pdf",
    bbox_inches="tight"
)

fig.savefig(
    f"{folder}/Spearman_Correlation_Heatmap.tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)

plt.show()

# ==========================================
# 8. EXPORT STATISTICAL TABLES
# ==========================================

corr.to_csv(
    f"{folder}/Spearman_Correlation_Matrix.csv"
)

p_values.to_csv(
    f"{folder}/Spearman_Unadjusted_P_Values.csv"
)

sample_sizes.to_csv(
    f"{folder}/Spearman_Sample_Sizes.csv"
)

display(corr.round(3))

print("Spearman correlation analysis completed.")


# In[ ]:


maharashtra.loc[
    maharashtra["income_per_capita_rs"].isna(),
    ["district", "income_per_capita_rs"]
]


# In[ ]:


display(corr.round(3))


# In[ ]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from libpysal.weights import Queen, lag_spatial
from esda.moran import Moran_BV
from matplotlib.lines import Line2D
import os

# ==========================================
# 1. CONFIGURATION
# ==========================================

folder = "results/Final_Figures"
os.makedirs(folder, exist_ok=True)

pairs = [
    ("hort", "index",
     "Horticultural Clusters", "Market Access"),

    ("hort", "credit_density",
     "Horticultural Clusters", "Farm Credit Density"),

    ("hort", "pack_density",
     "Horticultural Clusters", "Pack House Density"),

    ("cropping_intensity_pct", "index",
     "Cropping Intensity", "Market Access"),

    ("cropping_intensity_pct", "hort",
     "Cropping Intensity", "Horticultural Clusters")
]

colors = {
    "High-High": "#E31A1C",
    "Low-Low": "#2171B5",
    "High-Low": "#FDBF6F",
    "Low-High": "#6BAED6",
    "On axis": "#808080"
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12,
    "axes.titlesize": 15,
    "axes.titleweight": "bold"
})

fig, axes = plt.subplots(
    2, 3, figsize=(19, 12)
)

axes = axes.flatten()

results = []

# ==========================================
# 2. BIVARIATE MORAN'S I CALCULATION
# ==========================================

for k, (x_col, y_col, x_name, y_name) in enumerate(pairs):

    ax = axes[k]

    gdf = maharashtra.copy()

    gdf[x_col] = pd.to_numeric(
        gdf[x_col], errors="coerce"
    )

    gdf[y_col] = pd.to_numeric(
        gdf[y_col], errors="coerce"
    )

    valid = (
        np.isfinite(gdf[x_col])
        & np.isfinite(gdf[y_col])
        & gdf.geometry.notna()
        & ~gdf.geometry.is_empty
    )

    gdf = gdf.loc[valid].reset_index(drop=True)

    if (
        gdf[x_col].nunique() < 2
        or gdf[y_col].nunique() < 2
    ):
        ax.set_title("Insufficient variation")
        continue

    # Queen contiguity
    w = Queen.from_dataframe(
        gdf, use_index=True
    )

    w.transform = "r"

    if w.islands:
        raise ValueError(
            f"Neighbourless districts in {x_name}–{y_name}"
        )

    x = gdf[x_col].to_numpy()
    y = gdf[y_col].to_numpy()

    np.random.seed(42)

    bv = Moran_BV(
        x,
        y,
        w,
        permutations=9999
    )

    # Two-sided permutation p-value
    p_two = (
        1 + np.sum(
            np.abs(bv.sim) >= abs(bv.I)
        )
    ) / (len(bv.sim) + 1)

    # Standardise both variables
    zx = (x - x.mean()) / x.std(ddof=0)
    zy = (y - y.mean()) / y.std(ddof=0)

    # Spatial lag of Y
    lag_y = lag_spatial(w, zy)

    # ======================================
    # 3. CLASSIFY SCATTERPLOT QUADRANTS
    # ======================================

    cluster = np.full(
        len(zx),
        "On axis",
        dtype=object
    )

    cluster[(zx > 0) & (lag_y > 0)] = "High-High"
    cluster[(zx < 0) & (lag_y < 0)] = "Low-Low"
    cluster[(zx > 0) & (lag_y < 0)] = "High-Low"
    cluster[(zx < 0) & (lag_y > 0)] = "Low-High"

    cluster[
        np.isclose(zx, 0)
        | np.isclose(lag_y, 0)
    ] = "On axis"

    # ======================================
    # 4. GENERATE BIVARIATE SCATTERPLOT
    # ======================================

    for category, colour in colors.items():

        mask = cluster == category

        ax.scatter(
            zx[mask],
            lag_y[mask],
            color=colour,
            s=90,
            edgecolor="black",
            linewidth=0.6,
            alpha=0.9
        )

    # Regression line
    slope, intercept = np.polyfit(
        zx, lag_y, 1
    )

    xline = np.linspace(
        zx.min(), zx.max(), 150
    )

    ax.plot(
        xline,
        intercept + slope * xline,
        color="black",
        linewidth=2
    )

    ax.axhline(
        0, color="grey",
        linestyle="--", linewidth=1
    )

    ax.axvline(
        0, color="grey",
        linestyle="--", linewidth=1
    )

    letter = chr(97 + k)

    ax.set_title(
        f"({letter}) {x_name}\n"
        f"vs Neighbouring {y_name}\n"
        f"I = {bv.I:.4f}, p = {p_two:.4f}"
    )

    ax.set_xlabel(
        f"Standardised {x_name}",
        fontsize=11
    )

    ax.set_ylabel(
        f"Spatial Lag of {y_name}",
        fontsize=11
    )

    ax.grid(alpha=0.15)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Save statistical results
    results.append({
        "Variable_X": x_name,
        "Neighbouring_Variable_Y": y_name,
        "Districts": len(gdf),
        "Bivariate_Morans_I": bv.I,
        "Permutation_p_two_sided": p_two,
        "Permutations": 9999,
        "High_High": np.sum(cluster == "High-High"),
        "Low_Low": np.sum(cluster == "Low-Low"),
        "High_Low": np.sum(cluster == "High-Low"),
        "Low_High": np.sum(cluster == "Low-High"),
        "On_axis": np.sum(cluster == "On axis")
    })

# ==========================================
# 5. LEGEND AND LAYOUT
# ==========================================

axes[5].axis("off")

handles = [
    Line2D(
        [0], [0],
        marker="o",
        color="none",
        markerfacecolor=colour,
        markeredgecolor="black",
        markersize=10,
        label=category
    )
    for category, colour in colors.items()
]

axes[5].legend(
    handles=handles,
    loc="center",
    frameon=False,
    fontsize=15,
    title="Spatial Quadrants"
)

fig.suptitle(
    "Bivariate Spatial Autocorrelation of "
    "Agricultural Development Indicators",
    fontsize=20,
    fontweight="bold"
)

plt.tight_layout(
    rect=[0, 0, 1, 0.95]
)

# ==========================================
# 6. EXPORT FIGURES
# ==========================================

fig.savefig(
    f"{folder}/Bivariate_Moran_Scatterplots.png",
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    f"{folder}/Bivariate_Moran_Scatterplots.pdf",
    bbox_inches="tight"
)

fig.savefig(
    f"{folder}/Bivariate_Moran_Scatterplots.tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)

plt.show()

# ==========================================
# 7. FDR CORRECTION AND EXPORT
# ==========================================

results_df = pd.DataFrame(results)

p = results_df[
    "Permutation_p_two_sided"
].to_numpy()

order = np.argsort(p)
ranked = p[order]

q = ranked * len(p) / np.arange(
    1, len(p) + 1
)

q = np.minimum.accumulate(q[::-1])[::-1]
q = np.clip(q, 0, 1)

adjusted = np.empty(len(p))
adjusted[order] = q

results_df["FDR_Adjusted_p"] = adjusted

results_df["Significance_FDR"] = np.where(
    adjusted <= 0.05,
    "Significant",
    "Not significant"
)

results_df.to_csv(
    f"{folder}/Bivariate_Moran_Results.csv",
    index=False
)

display(results_df.round(4))

print("Bivariate Moran's I analysis completed.")


# In[ ]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from libpysal.weights import Queen, lag_spatial
from esda.moran import Moran_Local_BV
import os

# ==========================================
# 1. CONFIGURATION
# ==========================================

folder = "results/Final_Figures"
os.makedirs(folder, exist_ok=True)

pairs = [
    ("hort", "index",
     "(a) Horticulture – Market Access"),

    ("hort", "credit_density",
     "(b) Horticulture – Farm Credit"),

    ("cropping_intensity_pct", "index",
     "(c) Cropping Intensity – Market Access"),

    ("cropping_intensity_pct", "hort",
     "(d) Cropping Intensity – Horticulture")
]

colors = {
    "High-High": "#E31A1C",
    "Low-Low": "#2171B5",
    "High-Low": "#FDBF6F",
    "Low-High": "#6BAED6",
    "Not significant": "#D3D3D3",
    "Undefined": "#756BB1",
    "On axis": "#A6A6A6",
    "No data": "#FFFFFF"
}

quadrants = {
    1: "High-High",
    2: "Low-High",
    3: "Low-Low",
    4: "High-Low"
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12,
    "axes.titlesize": 16,
    "axes.titleweight": "bold"
})

# ==========================================
# 2. FDR CORRECTION FUNCTION
# ==========================================

def fdr_bh(p_values):

    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p), np.nan)

    valid = np.isfinite(p)
    pv = p[valid]

    if len(pv) == 0:
        return adjusted

    order = np.argsort(pv)
    ranked = pv[order]

    q = ranked * len(pv) / np.arange(
        1, len(pv) + 1
    )

    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)

    restored = np.empty(len(pv))
    restored[order] = q

    adjusted[valid] = restored

    return adjusted


map_results = []
statistical_results = []

# ==========================================
# 3. BIVARIATE LOCAL MORAN ANALYSIS
# ==========================================

for x_col, y_col, title in pairs:

    full = maharashtra.copy().reset_index(drop=True)

    full[x_col] = pd.to_numeric(
        full[x_col], errors="coerce"
    )

    full[y_col] = pd.to_numeric(
        full[y_col], errors="coerce"
    )

    valid = (
        np.isfinite(full[x_col])
        & np.isfinite(full[y_col])
        & full.geometry.notna()
        & ~full.geometry.is_empty
    )

    gdf = full.loc[valid].copy()

    if (
        gdf[x_col].nunique() < 2
        or gdf[y_col].nunique() < 2
    ):
        print(title, ": Insufficient variation")
        continue

    gdf["Original_Row"] = gdf.index
    gdf = gdf.reset_index(drop=True)

    # Queen spatial weights
    w = Queen.from_dataframe(
        gdf, use_index=True
    )

    w.transform = "r"

    x = gdf[x_col].to_numpy()
    y = gdf[y_col].to_numpy()

    # Bivariate Local Moran's I
    lisa = Moran_Local_BV(
        x,
        y,
        w,
        permutations=9999,
        seed=42,
        n_jobs=1,
        keep_simulations=True
    )

    # ======================================
    # 4. IDENTIFY UNDEFINED STATISTICS
    # ======================================

    simulations = np.asarray(lisa.sim)

    if simulations.shape[1] != len(gdf):
        raise ValueError(
            "Unexpected permutation array dimensions."
        )

    zx = (x - x.mean()) / x.std(ddof=0)
    zy = (y - y.mean()) / y.std(ddof=0)

    lag_y = lag_spatial(w, zy)

    simulation_sd = np.std(
        simulations, axis=0
    )

    undefined = (
        ~np.isfinite(simulation_sd)
        | np.isclose(simulation_sd, 0)
        | ~np.isfinite(lisa.Is)
        | np.isclose(zx, 0)
    )

    undefined[w.islands] = True

    # Conservative two-sided permutation p-values
    upper = (
        1 + np.sum(simulations >= lisa.Is, axis=0)
    ) / (simulations.shape[0] + 1)

    lower = (
        1 + np.sum(simulations <= lisa.Is, axis=0)
    ) / (simulations.shape[0] + 1)

    p = np.minimum(
        1, 2 * np.minimum(upper, lower)
    )

    p[undefined] = np.nan

    adjusted_p = fdr_bh(p)

    # ======================================
    # 5. CLASSIFY SPATIAL CLUSTERS
    # ======================================

    gdf["Local_Morans_I"] = lisa.Is
    gdf["Quadrant"] = lisa.q
    gdf["Raw_p"] = p
    gdf["FDR_p"] = adjusted_p

    gdf["LISA_Raw"] = "Not significant"
    gdf["LISA_FDR"] = "Not significant"

    for i in range(len(gdf)):

        if undefined[i]:

            gdf.loc[i, "LISA_Raw"] = "Undefined"
            gdf.loc[i, "LISA_FDR"] = "Undefined"

        elif np.isclose(lag_y[i], 0):

            gdf.loc[i, "LISA_Raw"] = "On axis"
            gdf.loc[i, "LISA_FDR"] = "On axis"

        else:

            if np.isfinite(p[i]) and p[i] <= 0.05:

                gdf.loc[i, "LISA_Raw"] = quadrants[
                    lisa.q[i]
                ]

            if (
                np.isfinite(adjusted_p[i])
                and adjusted_p[i] <= 0.05
            ):

                gdf.loc[i, "LISA_FDR"] = quadrants[
                    lisa.q[i]
                ]

    # Restore all districts
    full["LISA_Raw"] = "No data"
    full["LISA_FDR"] = "No data"

    for _, row in gdf.iterrows():

        original = int(row["Original_Row"])

        full.loc[original, "LISA_Raw"] = row["LISA_Raw"]
        full.loc[original, "LISA_FDR"] = row["LISA_FDR"]

    map_results.append((title, full))

    # Store district-level results
    gdf["Variable_X"] = x_col
    gdf["Variable_Y"] = y_col

    statistical_results.append(
        gdf[[
            "district",
            "Variable_X",
            "Variable_Y",
            "Local_Morans_I",
            "Quadrant",
            "Raw_p",
            "FDR_p",
            "LISA_Raw",
            "LISA_FDR"
        ]]
    )

    print("\n", "=" * 50)
    print(title)
    print("=" * 50)

    print("\nUnadjusted results:")
    print(full["LISA_Raw"].value_counts())

    print("\nFDR-adjusted results:")
    print(full["LISA_FDR"].value_counts())


# ==========================================
# 6. GENERATE FOUR-PANEL MAPS
# ==========================================

def export_bivariate_maps(
    cluster_column, filename
):

    fig, axes = plt.subplots(
        2, 2, figsize=(16, 13)
    )

    axes = axes.flatten()

    for ax, (title, gdf) in zip(
        axes, map_results
    ):

        for category, colour in colors.items():

            subset = gdf[
                gdf[cluster_column] == category
            ]

            if not subset.empty:

                subset.plot(
                    ax=ax,
                    color=colour,
                    edgecolor="#333333",
                    linewidth=0.55,
                    hatch="///" if category == "No data"
                    else None
                )

        ax.set_title(
            title,
            loc="left",
            fontsize=16
        )

        ax.set_axis_off()

    for ax in axes[len(map_results):]:
        ax.set_axis_off()

    # Common legend
    handles = [
        mpatches.Patch(
            facecolor=colour,
            edgecolor="black",
            label=category,
            hatch="///" if category == "No data"
            else None
        )
        for category, colour in colors.items()
    ]

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        fontsize=12,
        frameon=False
    )

    if cluster_column == "LISA_Raw":
        significance = "Unadjusted p ≤ 0.05"
    else:
        significance = "FDR-adjusted p ≤ 0.05"

    fig.suptitle(
        "Bivariate Local Spatial Associations\n"
        + significance,
        fontsize=19,
        fontweight="bold"
    )

    plt.tight_layout(
        rect=[0, 0.08, 1, 0.92]
    )

    fig.savefig(
        f"{folder}/{filename}.png",
        dpi=600,
        bbox_inches="tight"
    )

    fig.savefig(
        f"{folder}/{filename}.pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        f"{folder}/{filename}.tiff",
        dpi=600,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"}
    )

    plt.show()
    plt.close(fig)


# ==========================================
# 7. EXPORT BOTH FIGURE SETS
# ==========================================

export_bivariate_maps(
    "LISA_Raw",
    "Bivariate_LISA_Unadjusted"
)

export_bivariate_maps(
    "LISA_FDR",
    "Bivariate_LISA_FDR"
)

# ==========================================
# 8. EXPORT STATISTICAL RESULTS
# ==========================================

if statistical_results:

    final_results = pd.concat(
        statistical_results,
        ignore_index=True
    )

    final_results.to_csv(
        f"{folder}/Bivariate_LISA_Statistics.csv",
        index=False
    )

    display(final_results.head(15))

print("Bivariate LISA analysis completed.")


# In[ ]:


significant_districts = final_results[
    final_results["LISA_FDR"].isin([
        "High-High",
        "Low-Low",
        "High-Low",
        "Low-High"
    ])
]

display(
    significant_districts[[
        "district",
        "Variable_X",
        "Variable_Y",
        "Local_Morans_I",
        "Raw_p",
        "FDR_p",
        "LISA_FDR"
    ]]
)


# In[ ]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import os

# ==========================================
# 1. PREPARE DATA
# ==========================================

folder = "results/Final_Figures"
os.makedirs(folder, exist_ok=True)

gdf = maharashtra.copy().reset_index(drop=True)

columns = [
    "hort",
    "pack_houses",
    "area_000_km2",
    "index",
    "road_density",
    "credit_density"
]

for col in columns:

    gdf[col] = pd.to_numeric(
        gdf[col], errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

# ==========================================
# 2. PERCENTILE RANK FUNCTION
# ==========================================

def percentile_rank(series):

    n = series.notna().sum()

    if n <= 1:
        return pd.Series(
            np.nan, index=series.index
        )

    ranks = series.rank(
        method="average"
    )

    return 100 * (ranks - 1) / (n - 1)

# ==========================================
# 3. COUNT-BASED INFRASTRUCTURE GAP INDEX
# ==========================================

valid = (
    gdf["hort"].notna()
    & gdf["pack_houses"].notna()
    & (gdf["hort"] >= 0)
    & (gdf["pack_houses"] >= 0)
)

gdf["Horticulture_Rank"] = np.nan
gdf["Infrastructure_Rank"] = np.nan

gdf.loc[valid, "Horticulture_Rank"] = percentile_rank(
    gdf.loc[valid, "hort"]
)

gdf.loc[valid, "Infrastructure_Rank"] = percentile_rank(
    gdf.loc[valid, "pack_houses"]
)

gdf["HIGI"] = (
    gdf["Horticulture_Rank"]
    - gdf["Infrastructure_Rank"]
)

# District priority ranking
gdf["Gap_Rank"] = gdf["HIGI"].rank(
    ascending=False,
    method="min"
)

# ==========================================
# 4. DISTRICT TYPOLOGY
# ==========================================

hort_median = gdf.loc[valid, "hort"].median()

pack_median = gdf.loc[
    valid, "pack_houses"
].median()

gdf["Infrastructure_Typology"] = "No data"

for i, row in gdf.loc[valid].iterrows():

    high_hort = row["hort"] > hort_median
    high_pack = row["pack_houses"] > pack_median

    if high_hort and not high_pack:

        category = "High horticulture – Lower provision"

    elif high_hort and high_pack:

        category = "High horticulture – High provision"

    elif not high_hort and high_pack:

        category = "Lower horticulture – High provision"

    else:

        category = "Lower horticulture – Lower provision"

    gdf.loc[
        i, "Infrastructure_Typology"
    ] = category

# ==========================================
# 5. DENSITY-BASED SENSITIVITY ANALYSIS
# ==========================================

valid_density = (
    valid
    & gdf["area_000_km2"].notna()
    & (gdf["area_000_km2"] > 0)
)

gdf["Hort_Density"] = np.nan
gdf["Pack_Density_Check"] = np.nan

gdf.loc[valid_density, "Hort_Density"] = (
    gdf.loc[valid_density, "hort"]
    / gdf.loc[valid_density, "area_000_km2"]
)

gdf.loc[valid_density, "Pack_Density_Check"] = (
    gdf.loc[valid_density, "pack_houses"]
    / gdf.loc[valid_density, "area_000_km2"]
)

gdf["HIGI_Density"] = (
    percentile_rank(gdf["Hort_Density"])
    - percentile_rank(gdf["Pack_Density_Check"])
)

print("Correlation between count and density-based indices:")

print(
    gdf["HIGI"].corr(
        gdf["HIGI_Density"],
        method="spearman"
    )
)

# ==========================================
# 6. DISTRICT RANKING TABLE
# ==========================================

ranking = gdf[[
    "district",
    "hort",
    "pack_houses",
    "Horticulture_Rank",
    "Infrastructure_Rank",
    "HIGI",
    "HIGI_Density",
    "Gap_Rank",
    "Infrastructure_Typology",
    "index",
    "road_density",
    "credit_density"
]].sort_values(
    "HIGI", ascending=False
)

print("\nHighest relative infrastructure gaps:")

display(ranking.head(10).round(3))

ranking.to_csv(
    f"{folder}/Horticultural_Infrastructure_Gap_Ranking.csv",
    index=False
)

# ==========================================
# 7. VISUALISATION SETTINGS
# ==========================================

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12
})

map_gdf = gdf.to_crs(
    "+proj=lcc +lat_1=16 +lat_2=22 "
    "+lat_0=19 +lon_0=76 "
    "+datum=WGS84 +units=m +no_defs"
)

fig, axes = plt.subplots(
    1, 2, figsize=(18, 9)
)

# ==========================================
# 8. INFRASTRUCTURE GAP MAP
# ==========================================

map_gdf.plot(
    column="HIGI",
    cmap="RdBu_r",
    vmin=-100,
    vmax=100,
    edgecolor="#333333",
    linewidth=0.6,
    ax=axes[0],
    legend=True,
    legend_kwds={
        "label": "Relative Infrastructure Gap Index",
        "orientation": "horizontal",
        "shrink": 0.8,
        "pad": 0.03
    },
    missing_kwds={
        "color": "lightgrey",
        "hatch": "///",
        "label": "No data"
    }
)

axes[0].set_title(
    "(a) Horticultural Infrastructure Gap",
    fontsize=17,
    fontweight="bold"
)

# Label the five highest positive gap districts
top5 = map_gdf[
    map_gdf["HIGI"] > 0
].nlargest(5, "HIGI")

for _, row in top5.iterrows():

    point = row.geometry.representative_point()

    axes[0].text(
        point.x,
        point.y,
        row["district"],
        fontsize=11,
        ha="center",
        va="center",
        fontweight="bold",
        path_effects=[
            pe.withStroke(
                linewidth=2.5,
                foreground="white"
            )
        ]
    )

axes[0].set_axis_off()

# ==========================================
# 9. TOP 10 POSITIVE INFRASTRUCTURE GAPS
# ==========================================

top10 = ranking[
    ranking["HIGI"] > 0
].head(10).sort_values("HIGI")

axes[1].barh(
    top10["district"],
    top10["HIGI"],
    color="#C94C4C",
    edgecolor="#333333",
    linewidth=0.5
)

for i, value in enumerate(top10["HIGI"]):

    axes[1].text(
        value + 1,
        i,
        f"{value:.1f}",
        va="center",
        fontsize=12,
        fontweight="bold"
    )

axes[1].set_xlim(0, 110)

axes[1].set_xlabel(
    "Relative Infrastructure Gap Index",
    fontsize=13
)

axes[1].set_title(
    "(b) District-Level Relative Gap Ranking",
    fontsize=17,
    fontweight="bold"
)

axes[1].spines["top"].set_visible(False)
axes[1].spines["right"].set_visible(False)

axes[1].grid(
    axis="x",
    linestyle=":",
    alpha=0.3
)

plt.tight_layout()

# ==========================================
# 10. EXPORT FIGURES
# ==========================================

for extension in ["png", "pdf", "tiff"]:

    fig.savefig(
        f"{folder}/Horticultural_Infrastructure_Gap.{extension}",
        dpi=600,
        bbox_inches="tight",
        facecolor="white"
    )

plt.show()

# ==========================================
# 11. TYPOLOGY STATISTICS
# ==========================================

print("\nInfrastructure typology:")

print(
    gdf["Infrastructure_Typology"].value_counts()
)

print("\nInfrastructure gap analysis completed.")


# In[ ]:


import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

folder = "results/Final_Figures"

typology_colors = {
    "High horticulture – Lower provision": "#D73027",
    "High horticulture – High provision": "#1A9850",
    "Lower horticulture – High provision": "#4575B4",
    "Lower horticulture – Lower provision": "#D9D9D9",
    "No data": "#FFFFFF"
}

fig, axes = plt.subplots(
    1, 2, figsize=(18, 9)
)

# ------------------------------------------
# MAP A: INFRASTRUCTURE TYPOLOGY
# ------------------------------------------

for category, colour in typology_colors.items():

    subset = map_gdf[
        map_gdf["Infrastructure_Typology"] == category
    ]

    if not subset.empty:

        subset.plot(
            ax=axes[0],
            color=colour,
            edgecolor="#333333",
            linewidth=0.6,
            hatch="///" if category == "No data"
            else None
        )

handles = [
    mpatches.Patch(
        facecolor=colour,
        edgecolor="black",
        label=category
    )
    for category, colour in typology_colors.items()
]

axes[0].legend(
    handles=handles,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.12),
    frameon=False,
    fontsize=10,
    ncol=2
)

axes[0].set_title(
    "(a) Horticultural Infrastructure Typology",
    fontsize=16,
    fontweight="bold"
)

axes[0].set_axis_off()

# ------------------------------------------
# MAP B: DENSITY-BASED GAP INDEX
# ------------------------------------------

map_gdf.plot(
    column="HIGI_Density",
    cmap="RdBu_r",
    vmin=-100,
    vmax=100,
    edgecolor="#333333",
    linewidth=0.6,
    ax=axes[1],
    legend=True,
    legend_kwds={
        "orientation": "horizontal",
        "label": "Density-based Relative Gap Index",
        "shrink": 0.8,
        "pad": 0.03
    },
    missing_kwds={
        "color": "lightgrey",
        "hatch": "///"
    }
)

axes[1].set_title(
    "(b) Area-Adjusted Infrastructure Gap",
    fontsize=16,
    fontweight="bold"
)

axes[1].set_axis_off()

plt.tight_layout()

for extension in ["png", "pdf", "tiff"]:

    fig.savefig(
        f"{folder}/Infrastructure_Typology_and_Sensitivity.{extension}",
        dpi=600,
        bbox_inches="tight"
    )

plt.show()

print("Infrastructure typology maps exported successfully.")


# In[ ]:


display(
    ranking[ranking["HIGI"] > 0].nlargest(
        10, "HIGI", keep="all"
    ).round(3)
)


# In[ ]:


import numpy as np
import matplotlib.pyplot as plt

priority = ranking[
    ranking["HIGI"] > 0
].nlargest(
    10, "HIGI", keep="all"
)

priority = priority.sort_values(
    ["HIGI", "HIGI_Density"],
    ascending=[True, True]
)

y = np.arange(len(priority))
height = 0.35

fig, ax = plt.subplots(figsize=(12, 8))

ax.barh(
    y - height/2,
    priority["HIGI"],
    height,
    color="#C94C4C",
    label="Count-based HIGI"
)

ax.barh(
    y + height/2,
    priority["HIGI_Density"],
    height,
    color="#397DB2",
    label="Density-based HIGI"
)

ax.set_yticks(y)
ax.set_yticklabels(
    priority["district"],
    fontsize=13
)

ax.set_xlabel(
    "Relative Infrastructure Gap Index",
    fontsize=13
)

ax.set_title(
    "Sensitivity of Horticultural Infrastructure "
    "Gap Rankings",
    fontsize=17,
    fontweight="bold"
)

ax.legend(frameon=False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.grid(
    axis="x",
    linestyle=":",
    alpha=0.3
)

plt.tight_layout()

for extension in ["png", "pdf", "tiff"]:

    fig.savefig(
        f"results/Final_Figures/HIGI_Sensitivity_Comparison.{extension}",
        dpi=600,
        bbox_inches="tight"
    )

plt.show()

priority.to_csv(
    "results/Final_Figures/HIGI_Priority_Districts.csv",
    index=False
)


# In[ ]:


from pathlib import Path
from datetime import datetime
import shutil
import sys
import platform
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. CREATE FINAL ARTICLE FOLDER
# ==========================================

project = Path.cwd()
source = project / "results"
latest = source / "Final_Figures"

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

final = project / f"ICSSR_Article1_FINAL_{stamp}"

folders = {
    "main": final / "01_Main_Figures",
    "supp": final / "02_Supplementary_Figures",
    "tables": final / "03_Final_Tables",
    "spatial": final / "04_Spatial_Data",
    "code": final / "05_Reproducibility",
    "review": final / "06_Baseline_Review"
}

for folder in folders.values():
    folder.mkdir(parents=True, exist_ok=True)

missing = []

# ==========================================
# 2. SAFE FILE-COPY FUNCTIONS
# ==========================================

def copy_file(filename, destination, roots=None):

    if roots is None:
        roots = [latest, source]

    for root in roots:

        candidate = root / filename

        if candidate.is_file():

            shutil.copy2(
                candidate,
                destination / candidate.name
            )

            return True

    missing.append(filename)
    return False


def copy_figure(stem, destination):

    found = False

    for extension in [".png", ".pdf", ".tiff"]:

        for root in [latest, source]:

            candidate = root / (stem + extension)

            if candidate.is_file():

                shutil.copy2(
                    candidate,
                    destination / candidate.name
                )

                found = True
                break

    if not found:
        missing.append(stem)

# ==========================================
# 3. FINAL MAIN FIGURES
# ==========================================

main_figures = [
    "Maharashtra_Agro_Climatic_Zones",
    "Market_Access_Index_Improved",
    "Spearman_Correlation_Heatmap",
    "Moran_Scatterplots",
    "Bivariate_Moran_Scatterplots",
    "Infrastructure_Typology_and_Sensitivity",
    "HIGI_Sensitivity_Comparison"
]

for stem in main_figures:
    copy_figure(stem, folders["main"])

# ==========================================
# 4. SUPPLEMENTARY FIGURES
# ==========================================

supplementary_figures = [
    "Figure_01_FDR_Adjusted_LISA",
    "Figure_02_Unadjusted_LISA",
    "Bivariate_LISA_Unadjusted",
    "Bivariate_LISA_FDR"
]

for stem in supplementary_figures:
    copy_figure(stem, folders["supp"])

# ==========================================
# 5. EARLIER BASELINE FIGURES
# ==========================================

baseline_figures = [
    "figure1_districts",
    "figure2_product_mix",
    "figure3_crop_clusters",
    "figure5_export_production",
    "Maharashtra_Comparative_Maps"
]

for stem in baseline_figures:
    copy_figure(stem, folders["review"])

# Older figure4_market_access is excluded
# because Market_Access_Index_Improved replaces it.

# ==========================================
# 6. FINAL STATISTICAL TABLES
# ==========================================

table_files = [
    "Spearman_Correlation_Matrix.csv",
    "Spearman_Unadjusted_P_Values.csv",
    "Spearman_Sample_Sizes.csv",
    "Global_Morans_I_Table.csv",
    "Moran_Scatterplot_Statistics.csv",
    "Corrected_LISA_Results.csv",
    "Bivariate_Moran_Results.csv",
    "Bivariate_LISA_Statistics.csv",
    "Horticultural_Infrastructure_Gap_Ranking.csv",
    "HIGI_Priority_Districts.csv"
]

for filename in table_files:
    copy_file(filename, folders["tables"])

# ==========================================
# 7. FINAL DISTRICT DATABASE
# ==========================================

district_data = maharashtra.drop(
    columns=[maharashtra.geometry.name]
).copy()

district_data.to_csv(
    folders["tables"] / "District_Database_Final.csv",
    index=False
)

maharashtra.to_file(
    folders["spatial"] / "Maharashtra_District_Final.geojson",
    driver="GeoJSON"
)

try:

    maharashtra.to_file(
        folders["spatial"] / "Maharashtra_District_Final.gpkg",
        layer="districts",
        driver="GPKG"
    )

except Exception as error:

    print("GeoPackage export warning:", error)

# ==========================================
# 8. CORRECTED INFRASTRUCTURE GAP FIGURE
# ==========================================

ranking_path = (
    folders["tables"]
    / "Horticultural_Infrastructure_Gap_Ranking.csv"
)

if ranking_path.exists():

    final_ranking = pd.read_csv(ranking_path)

    # Keep all tied districts
    priority = final_ranking[
        final_ranking["HIGI"] > 0
    ].nlargest(
        10, "HIGI", keep="all"
    )

    priority.to_csv(
        folders["tables"] / "HIGI_Priority_Districts.csv",
        index=False
    )

    plot_rank = priority.sort_values(
        ["HIGI", "HIGI_Density"]
    )

    map_final = maharashtra.copy()

    map_final = map_final.drop(
        columns=["HIGI", "HIGI_Density"],
        errors="ignore"
    )

    map_final = map_final.merge(
        final_ranking[[
            "district",
            "HIGI",
            "HIGI_Density"
        ]],
        on="district",
        how="left",
        validate="one_to_one"
    )

    map_final = map_final.to_crs(
        "+proj=lcc +lat_1=16 +lat_2=22 "
        "+lat_0=19 +lon_0=76 "
        "+datum=WGS84 +units=m +no_defs"
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(17, 9)
    )

    map_final.plot(
        column="HIGI",
        cmap="RdBu_r",
        vmin=-100,
        vmax=100,
        edgecolor="#333333",
        linewidth=0.6,
        legend=True,
        ax=axes[0],
        legend_kwds={
            "orientation": "horizontal",
            "label": "Relative Infrastructure Gap Index",
            "shrink": 0.8,
            "pad": 0.03
        },
        missing_kwds={
            "color": "lightgrey",
            "hatch": "///"
        }
    )

    axes[0].set_title(
        "(a) Horticultural Infrastructure Gap",
        fontsize=16,
        fontweight="bold"
    )

    axes[0].set_axis_off()

    axes[1].barh(
        plot_rank["district"],
        plot_rank["HIGI"],
        color="#C94C4C",
        edgecolor="#333333",
        linewidth=0.5
    )

    for i, value in enumerate(plot_rank["HIGI"]):

        axes[1].text(
            value + 0.8,
            i,
            f"{value:.1f}",
            va="center"
        )

    axes[1].set_xlim(0, 110)

    axes[1].set_title(
        "(b) Highest Relative Gap Districts",
        fontsize=16,
        fontweight="bold"
    )

    axes[1].set_xlabel(
        "Relative Infrastructure Gap Index"
    )

    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()

    for extension in ["png", "pdf", "tiff"]:

        fig.savefig(
            folders["main"] /
            f"Horticultural_Infrastructure_Gap_Final.{extension}",
            dpi=600,
            bbox_inches="tight"
        )

    plt.close(fig)

    print(
        "Corrected priority ranking exported:",
        len(priority), "districts"
    )

# ==========================================
# 9. EXTRACT SIGNIFICANT BIVARIATE DISTRICTS
# ==========================================

lisa_path = (
    folders["tables"]
    / "Bivariate_LISA_Statistics.csv"
)

if lisa_path.exists():

    lisa_data = pd.read_csv(lisa_path)

    significant = lisa_data[
        lisa_data["LISA_FDR"].isin([
            "High-High",
            "Low-Low",
            "High-Low",
            "Low-High"
        ])
    ]

    significant.to_csv(
        folders["tables"] /
        "Significant_Bivariate_LISA_Districts.csv",
        index=False
    )

# ==========================================
# 10. COMBINE LATEST CSV TABLES INTO EXCEL
# ==========================================

excel_path = (
    folders["tables"]
    / "ICSSR_Article1_FINAL_Results.xlsx"
)

try:

    with pd.ExcelWriter(
        excel_path,
        engine="openpyxl"
    ) as writer:

        sheet_index = []

        for i, file in enumerate(
            sorted(folders["tables"].glob("*.csv")),
            start=1
        ):

            table = pd.read_csv(file)

            sheet_name = (
                f"T{i:02d}_" + file.stem
            )[:31]

            table.to_excel(
                writer,
                sheet_name=sheet_name,
                index=False
            )

            sheet_index.append({
                "Worksheet": sheet_name,
                "Source_File": file.name,
                "Rows": len(table)
            })

        pd.DataFrame(sheet_index).to_excel(
            writer,
            sheet_name="Table_Index",
            index=False
        )

except Exception as error:

    print("Excel export warning:", error)
    print("Individual CSV files remain saved.")

# ==========================================
# 11. SAVE REPRODUCIBILITY FILES
# ==========================================

code_files = [
    "ICSSR_Article1_Analysis.ipynb",
    "article1_analysis.py",
    "requirements.txt",
    "README.md"
]

for filename in code_files:

    candidate = project / filename

    if candidate.is_file():

        shutil.copy2(
            candidate,
            folders["code"] / filename
        )

# Preserve project input data when available
data_folder = project / "data"

if data_folder.is_dir():

    shutil.copytree(
        data_folder,
        folders["code"] / "Input_Data",
        dirs_exist_ok=True
    )

environment_info = (
    f"Python: {sys.version}\n"
    f"Platform: {platform.platform()}\n"
    f"Pandas: {pd.__version__}\n"
    f"NumPy: {np.__version__}\n"
)

(
    folders["code"] / "Software_Environment.txt"
).write_text(
    environment_info,
    encoding="utf-8"
)

# ==========================================
# 12. FINAL FILE INVENTORY
# ==========================================

inventory = []

for file in sorted(final.rglob("*")):

    if file.is_file():

        inventory.append({
            "Folder": str(
                file.parent.relative_to(final)
            ),
            "Filename": file.name,
            "Size_MB": round(
                file.stat().st_size / 1024**2, 3
            )
        })

inventory_df = pd.DataFrame(inventory)

inventory_df.to_csv(
    final / "Final_File_Inventory.csv",
    index=False
)

(final / "Missing_Expected_Files.txt").write_text(
    "\n".join(missing) if missing else "None",
    encoding="utf-8"
)

print("\n" + "=" * 60)
print("FINAL ARTICLE EXPORT COMPLETED")
print("=" * 60)

print("\nFinal folder:")
print(final)

print("\nFiles exported:", len(inventory_df))

if missing:

    print("\nExpected files not found:")
    for file in missing:
        print("-", file)

else:

    print("\nAll expected files located.")

# Open the final folder in Windows
import os

os.startfile(str(final))


# In[ ]:


import json

with open("data/boundaries/metadata.json",
          "r", encoding="utf-8") as f:
    metadata = json.load(f)

print(json.dumps(metadata, indent=4))


# In[ ]:


import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.stats import spearmanr, rankdata
from libpysal.weights import Queen
from esda.moran import Moran, Moran_BV
from pyproj import Geod

# Output folder
folder = Path("results/Final_Figures/Cross_Check")
folder.mkdir(parents=True, exist_ok=True)

SEED = 42
PERMUTATIONS = 9999
SIMULATIONS = 5000

audit = maharashtra.copy().reset_index(drop=True)

numeric_columns = [
    "hort",
    "index",
    "cropping_intensity_pct",
    "credit_density",
    "pack_houses",
    "pack_density",
    "area_000_km2",
    "distance",
    "latitude",
    "longitude"
]

for col in numeric_columns:

    audit[col] = pd.to_numeric(
        audit[col], errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

assert not audit["district"].duplicated().any(), \
    "Duplicate districts detected"

print("District records:", len(audit))
print("Unique districts:", audit["district"].nunique())
print("Agro-climatic zones:", audit["zone"].nunique())

print("\nMissing values:")
print(audit[numeric_columns].isna().sum())

# Check pack house density calculation
calculated_density = (
    audit["pack_houses"]
    / audit["area_000_km2"]
)

print("\nMaximum density discrepancy:")

print(
    np.nanmax(
        abs(calculated_density - audit["pack_density"])
    )
)

print("\nData validation completed.")


# In[ ]:


# ==========================================
# SPATIAL WEIGHTS
# ==========================================

def make_weights(frame):

    w = Queen.from_dataframe(
        frame.reset_index(drop=True),
        use_index=True
    )

    w.transform = "r"

    if w.islands:
        raise ValueError(
            f"Neighbourless districts: {w.islands}"
        )

    return w


# ==========================================
# MORAN STATISTICS
# ==========================================

def calculate_moran(x, w, y=None, permutations=9999):

    np.random.seed(SEED)

    x = np.asarray(x, dtype=float)

    if y is None:

        model = Moran(
            x, w, permutations=permutations
        )

    else:

        model = Moran_BV(
            x,
            np.asarray(y, dtype=float),
            w,
            permutations=permutations
        )

    if permutations == 0:
        return model.I, np.nan, np.nan, np.nan

    sims = np.asarray(model.sim)

    # Two-sided absolute-statistic permutation test
    p_absolute = (
        1 + np.sum(
            np.abs(sims) >= abs(model.I)
        )
    ) / (len(sims) + 1)

    # Two-sided test centred on the null expectation
    expected = -1 / (len(x) - 1) if y is None else 0

    p_centered = (
        1 + np.sum(
            np.abs(sims - expected)
            >= abs(model.I - expected)
        )
    ) / (len(sims) + 1)

    return model.I, model.p_sim, p_absolute, p_centered


# ==========================================
# ANALYSIS SPECIFICATIONS
# ==========================================

tests = [
    ("Market Access", "index", None, 0.2970),
    ("Horticultural Clusters", "hort", None, 0.3691),
    ("Cropping Intensity", "cropping_intensity_pct", None, 0.3528),

    ("Horticulture - Market Access",
     "hort", "index", 0.2676),

    ("Horticulture - Farm Credit",
     "hort", "credit_density", 0.2883),

    ("Horticulture - Pack House Density",
     "hort", "pack_density", 0.0847),

    ("Cropping Intensity - Market Access",
     "cropping_intensity_pct", "index", -0.4546),

    ("Cropping Intensity - Horticulture",
     "cropping_intensity_pct", "hort", -0.3989)
]

results = []

for name, x_col, y_col, original in tests:

    cols = [x_col] if y_col is None else [x_col, y_col]

    frame = audit.dropna(
        subset=cols + ["geometry"]
    ).reset_index(drop=True)

    w = make_weights(frame)

    I, p_sim, p_abs, p_centered = calculate_moran(
        frame[x_col],
        w,
        None if y_col is None else frame[y_col],
        PERMUTATIONS
    )

    results.append({
        "Analysis": name,
        "Districts": len(frame),
        "Previously_Reported_I": original,
        "Recalculated_I": I,
        "Absolute_Difference": abs(I - original),
        "PySAL_p_sim": p_sim,
        "Two_Sided_p": p_abs,
        "Null_Centered_p": p_centered,
        "Verification": (
            "MATCH"
            if abs(I - original) < 0.0001
            else "CHECK"
        )
    })

original_check = pd.DataFrame(results)

display(original_check.round(4))

original_check.to_csv(
    folder / "01_Original_Moran_Verification.csv",
    index=False
)


# In[ ]:


# ==========================================
# RESIDUALISATION FUNCTION
# ==========================================

def residualise(values, controls):

    y = np.asarray(values, dtype=float)

    X = np.asarray(controls, dtype=float)

    if X.ndim == 1:
        X = X.reshape(-1, 1)

    # Add intercept
    X = np.column_stack([
        np.ones(len(y)), X
    ])

    beta = np.linalg.lstsq(
        X, y, rcond=None
    )[0]

    predicted = X @ beta

    return y - predicted


# ==========================================
# FOUR KEY SPATIAL RELATIONSHIPS
# ==========================================

gradient_tests = [
    (
        "Cropping Intensity - Market Access",
        "cropping_intensity_pct",
        "index",
        -0.299
    ),
    (
        "Cropping Intensity - Horticulture",
        "cropping_intensity_pct",
        "hort",
        -0.146
    ),
    (
        "Horticultural Clusters",
        "hort",
        None,
        -0.016
    ),
    (
        "Market Access",
        "index",
        None,
        0.132
    )
]

gradient_results = []

for name, x_col, y_col, reported_adjusted in gradient_tests:

    required = [
        x_col, "distance", "zone", "geometry"
    ]

    if y_col is not None:
        required.append(y_col)

    frame = audit.dropna(
        subset=required
    ).reset_index(drop=True)

    w = make_weights(frame)

    x = frame[x_col].to_numpy()

    y = (
        None if y_col is None
        else frame[y_col].to_numpy()
    )

    distance = frame["distance"].to_numpy()

    # Agro-climatic zone dummy variables
    zones = pd.get_dummies(
        frame["zone"],
        drop_first=True,
        dtype=float
    ).to_numpy()

    joint_controls = np.column_stack([
        distance, zones
    ])

    specifications = {
        "Original": (
            x, y
        ),

        "Distance adjusted": (
            residualise(x, distance),
            None if y is None
            else residualise(y, distance)
        ),

        "Agro-climatic zone adjusted": (
            residualise(x, zones),
            None if y is None
            else residualise(y, zones)
        ),

        "Distance and zone jointly adjusted": (
            residualise(x, joint_controls),
            None if y is None
            else residualise(y, joint_controls)
        ),

        "Distance then zone adjusted": (
            residualise(
                residualise(x, distance), zones
            ),
            None if y is None else residualise(
                residualise(y, distance), zones
            )
        )
    }

    for specification, (xx, yy) in specifications.items():

        I, p_sim, p_abs, p_centered = calculate_moran(
            xx, w, yy, PERMUTATIONS
        )

        gradient_results.append({
            "Analysis": name,
            "Specification": specification,
            "Districts": len(frame),
            "Morans_I": I,
            "PySAL_p_sim": p_sim,
            "Two_Sided_p": p_abs,
            "Null_Centered_p": p_centered,
            "Reported_Distance_Adjusted_I": (
                reported_adjusted
                if specification == "Distance adjusted"
                else np.nan
            )
        })

gradient_df = pd.DataFrame(gradient_results)

display(gradient_df.round(4))

gradient_df.to_csv(
    folder / "02_Gradient_Adjustment_Verification.csv",
    index=False
)


# In[ ]:


partial_pairs = [
    ("hort", "index", "Horticulture - Market Access"),
    ("hort", "credit_density", "Horticulture - Farm Credit"),
    (
        "cropping_intensity_pct",
        "index",
        "Cropping Intensity - Market Access"
    ),
    (
        "cropping_intensity_pct",
        "hort",
        "Cropping Intensity - Horticulture"
    )
]

partial_results = []

for x_col, y_col, name in partial_pairs:

    subset = audit[[
        x_col, y_col, "distance"
    ]].dropna()

    x_rank = rankdata(subset[x_col])
    y_rank = rankdata(subset[y_col])
    distance_rank = rankdata(subset["distance"])

    x_residual = residualise(
        x_rank, distance_rank
    )

    y_residual = residualise(
        y_rank, distance_rank
    )

    partial_rho = np.corrcoef(
        x_residual, y_residual
    )[0, 1]

    original_rho = spearmanr(
        subset[x_col],
        subset[y_col]
    ).statistic

    # Alternative: Spearman on raw OLS residuals
    residual_rho = spearmanr(
        residualise(
            subset[x_col], subset["distance"]
        ),
        residualise(
            subset[y_col], subset["distance"]
        )
    ).statistic

    partial_results.append({
        "Relationship": name,
        "Districts": len(subset),
        "Original_Spearman": original_rho,
        "Partial_Spearman_Distance": partial_rho,
        "Spearman_OLS_Residuals": residual_rho
    })

partial_df = pd.DataFrame(partial_results)

display(partial_df.round(4))

partial_df.to_csv(
    folder / "03_Partial_Spearman_Verification.csv",
    index=False
)


# In[ ]:


# WGS84 ellipsoid
geod = Geod(ellps="WGS84")

# Districts with at least three recorded pack houses
centres = audit[
    audit["pack_houses"] >= 3
].dropna(
    subset=["latitude", "longitude"]
)

distance_results = []

for _, district in audit.iterrows():

    if pd.isna(district["latitude"]) or \
       pd.isna(district["longitude"]):

        continue

    candidates = []

    for _, centre in centres.iterrows():

        if district["district"] == centre["district"]:
            continue

        _, _, distance_m = geod.inv(
            district["longitude"],
            district["latitude"],
            centre["longitude"],
            centre["latitude"]
        )

        candidates.append({
            "Nearest_District": centre["district"],
            "Listed_Pack_Houses": centre["pack_houses"],
            "Distance_km": distance_m / 1000
        })

    if candidates:

        nearest = min(
            candidates,
            key=lambda d: d["Distance_km"]
        )

        distance_results.append({
            "District": district["district"],
            "Own_Pack_Houses": district["pack_houses"],
            **nearest
        })

distance_df = pd.DataFrame(distance_results)

distance_df = distance_df.sort_values(
    "Distance_km",
    ascending=False
)

display(
    distance_df[
        distance_df["District"].isin([
            "Nagpur",
            "Wardha",
            "Akola",
            "Buldhana",
            "Kolhapur"
        ])
    ].round(2)
)

distance_df.to_csv(
    folder / "04_Nearest_Pack_House_Centre_Verification.csv",
    index=False
)


# In[ ]:


def percentile_score(values):

    values = np.asarray(values, dtype=float)

    return 100 * (
        rankdata(values, method="average") - 1
    ) / (len(values) - 1)


gap_data = audit.dropna(
    subset=[
        "hort",
        "pack_houses",
        "area_000_km2"
    ]
).copy().reset_index(drop=True)

gap_data = gap_data[
    (gap_data["area_000_km2"] > 0)
    & (gap_data["hort"] >= 0)
    & (gap_data["pack_houses"] >= 0)
].reset_index(drop=True)

hort = gap_data["hort"].to_numpy()

pack = gap_data["pack_houses"].to_numpy()

area = gap_data["area_000_km2"].to_numpy()

gap_data["HIGI_Count"] = (
    percentile_score(hort)
    - percentile_score(pack)
)

gap_data["HIGI_Density"] = (
    percentile_score(hort / area)
    - percentile_score(pack / area)
)

gap_data["Gap_Rank"] = (
    gap_data["HIGI_Count"].rank(
        method="min", ascending=False
    )
)

rho = spearmanr(
    gap_data["HIGI_Count"],
    gap_data["HIGI_Density"]
).statistic

print("Count-density rank correlation:", rho)

higi_check = gap_data[[
    "district",
    "hort",
    "pack_houses",
    "HIGI_Count",
    "HIGI_Density",
    "Gap_Rank"
]].sort_values(
    "HIGI_Count", ascending=False
)

display(
    higi_check.nlargest(
        10, "HIGI_Count", keep="all"
    ).round(4)
)

higi_check.to_csv(
    folder / "05_HIGI_Verification.csv",
    index=False
)


# In[ ]:


rng = np.random.default_rng(SEED)

hort_rank = percentile_score(hort)

zero_districts = np.flatnonzero(
    pack == 0
)

baseline_score = (
    hort_rank - percentile_score(pack)
)

# Retain all ties at the cutoff
def top_priority(scores, n=11):

    n = min(n, len(scores))

    cutoff = np.sort(scores)[-n]

    return scores >= cutoff - 1e-10


baseline_priority = top_priority(
    baseline_score, 11
)

simulation_results = []

for missing_units in [3, 5, 8]:

    if missing_units > len(zero_districts):

        print(
            "Insufficient zero districts:",
            missing_units
        )

        continue

    frequency = np.zeros(
        len(gap_data), dtype=int
    )

    total_selected = []

    for run in range(SIMULATIONS):

        simulated_pack = pack.copy()

        affected_districts = rng.choice(
            zero_districts,
            size=missing_units,
            replace=False
        )

        simulated_pack[
            affected_districts
        ] += 1

        simulated_score = (
            hort_rank
            - percentile_score(simulated_pack)
        )

        selected = top_priority(
            simulated_score, 11
        )

        frequency += selected.astype(int)

        total_selected.append(
            selected.sum()
        )

    for i in range(len(gap_data)):

        simulation_results.append({
            "District": gap_data.loc[i, "district"],
            "Baseline_HIGI": baseline_score[i],
            "Baseline_Priority": baseline_priority[i],
            "Missing_Units": missing_units,
            "Simulations": SIMULATIONS,
            "Retention_Percent": (
                100 * frequency[i] / SIMULATIONS
            ),
            "Mean_Selected_Districts": (
                np.mean(total_selected)
            )
        })

simulation_df = pd.DataFrame(
    simulation_results
)

priority_simulation = simulation_df[
    simulation_df["Baseline_Priority"]
]

simulation_table = priority_simulation.pivot(
    index="District",
    columns="Missing_Units",
    values="Retention_Percent"
)

simulation_table.columns = [
    f"{c}_Missing_Units"
    for c in simulation_table.columns
]

display(simulation_table.round(2))

simulation_df.to_csv(
    folder / "06_Missing_Infrastructure_Simulation.csv",
    index=False
)

simulation_table.to_csv(
    folder / "06_Priority_Ranking_Stability.csv"
)


# In[ ]:


fig, ax = plt.subplots(
    figsize=(13, 8)
)

simulation_table.plot(
    kind="barh",
    ax=ax,
    color=[
        "#3182BD",
        "#FDAE6B",
        "#CB181D"
    ]
)

ax.set_xlabel(
    "Priority-group retention across simulations (%)"
)

ax.set_ylabel("District")

ax.set_title(
    "Sensitivity of Infrastructure Priority Rankings\n"
    "to Hypothetical Missing Pack Houses",
    fontweight="bold",
    fontsize=17
)

ax.set_xlim(0, 105)

ax.legend(
    title="Underreporting scenario",
    frameon=False
)

ax.axvline(
    90,
    color="grey",
    linestyle="--",
    linewidth=1
)

plt.tight_layout()

for ext in ["png", "pdf", "tiff"]:

    fig.savefig(
        folder / f"Priority_Ranking_Robustness.{ext}",
        dpi=600,
        bbox_inches="tight"
    )

plt.show()


# In[ ]:


loo_results = []

for name, x_col, y_col, original in tests:

    required = [x_col, "geometry"]

    if y_col is not None:
        required.append(y_col)

    full = audit.dropna(
        subset=required
    ).reset_index(drop=True)

    w_full = make_weights(full)

    full_I, _, _, _ = calculate_moran(
        full[x_col],
        w_full,
        None if y_col is None
        else full[y_col],
        permutations=0
    )

    for district in full["district"]:

        subset = full[
            full["district"] != district
        ].reset_index(drop=True)

        try:

            w = make_weights(subset)

            I, _, _, _ = calculate_moran(
                subset[x_col],
                w,
                None if y_col is None
                else subset[y_col],
                permutations=0
            )

            loo_results.append({
                "Analysis": name,
                "Excluded_District": district,
                "Original_I": full_I,
                "Recalculated_I": I,
                "Change": I - full_I,
                "Sign_Reversed": (
                    np.sign(I) != np.sign(full_I)
                ),
                "Status": "Evaluated"
            })

        except ValueError as error:

            loo_results.append({
                "Analysis": name,
                "Excluded_District": district,
                "Original_I": full_I,
                "Recalculated_I": np.nan,
                "Change": np.nan,
                "Sign_Reversed": np.nan,
                "Status": str(error)
            })

loo_df = pd.DataFrame(loo_results)

loo_summary = loo_df.groupby(
    "Analysis"
).agg(
    Original_I=("Original_I", "first"),
    Minimum_I=("Recalculated_I", "min"),
    Maximum_I=("Recalculated_I", "max"),
    Evaluated_Runs=("Recalculated_I", "count"),
    Sign_Reversals=("Sign_Reversed", "sum")
).reset_index()

display(loo_summary.round(4))

loo_df.to_csv(
    folder / "07_Leave_One_Out_Details.csv",
    index=False
)

loo_summary.to_csv(
    folder / "07_Leave_One_Out_Summary.csv",
    index=False
)


# In[ ]:


with pd.ExcelWriter(
    folder / "FINAL_Statistical_Validation.xlsx",
    engine="openpyxl"
) as writer:

    original_check.to_excel(
        writer,
        sheet_name="Original_Moran",
        index=False
    )

    gradient_df.to_excel(
        writer,
        sheet_name="Gradient_Adjustment",
        index=False
    )

    partial_df.to_excel(
        writer,
        sheet_name="Partial_Spearman",
        index=False
    )

    distance_df.to_excel(
        writer,
        sheet_name="Infrastructure_Distance",
        index=False
    )

    higi_check.to_excel(
        writer,
        sheet_name="Gap_Index",
        index=False
    )

    simulation_table.to_excel(
        writer,
        sheet_name="Simulation_Stability"
    )

    loo_summary.to_excel(
        writer,
        sheet_name="Leave_One_Out_Summary",
        index=False
    )

    loo_df.to_excel(
        writer,
        sheet_name="Leave_One_Out_Details",
        index=False
    )

print("FINAL STATISTICAL VALIDATION COMPLETED")
print(folder.resolve())

import os
os.startfile(folder.resolve())


# In[ ]:


import numpy as np
import matplotlib.pyplot as plt

specifications = [
    "Original",
    "Distance adjusted",
    "Agro-climatic zone adjusted",
    "Distance and zone jointly adjusted"
]

plot_data = gradient_df[
    gradient_df["Specification"].isin(specifications)
].pivot(
    index="Analysis",
    columns="Specification",
    values="Morans_I"
)

plot_data = plot_data[specifications]

fig, ax = plt.subplots(figsize=(14, 8))

plot_data.plot(
    kind="barh",
    ax=ax,
    color=[
        "#424B54",
        "#3182BD",
        "#FDAE6B",
        "#756BB1"
    ],
    width=0.8
)

ax.axvline(
    0, color="black", linewidth=1
)

ax.set_xlabel(
    "Moran's I",
    fontsize=14
)

ax.set_ylabel("")

ax.set_title(
    "Sensitivity of Spatial Associations to "
    "Geographical Adjustment",
    fontsize=18,
    fontweight="bold"
)

ax.legend(
    title="Model specification",
    frameon=False,
    fontsize=11
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.grid(
    axis="x",
    alpha=0.2
)

plt.tight_layout()

for ext in ["png", "pdf", "tiff"]:

    fig.savefig(
        folder / f"Spatial_Gradient_Robustness.{ext}",
        dpi=600,
        bbox_inches="tight"
    )

plt.show()


# In[ ]:


import sys
import platform
import pandas as pd
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

packages = [
    "jupyterlab",
    "notebook",
    "ipykernel",
    "IPython",
    "numpy",
    "pandas",
    "scipy",
    "geopandas",
    "matplotlib",
    "seaborn",
    "pysal",
    "libpysal",
    "esda",
    "splot",
    "statsmodels",
    "scikit-learn",
    "shapely",
    "pyproj",
    "pyogrio",
    "fiona",
    "GDAL",
    "openpyxl",
    "xlsxwriter",
    "pillow",
    "requests",
    "mapclassify",
    "contextily",
    "adjustText",
    "matplotlib-scalebar"
]

records = [
    {"Software": "Python", "Version": platform.python_version()},
    {"Software": "Operating System", "Version": platform.platform()}
]

for package in packages:
    try:
        records.append({
            "Software": package,
            "Version": version(package)
        })
    except PackageNotFoundError:
        records.append({
            "Software": package,
            "Version": "Not installed"
        })

software_versions = pd.DataFrame(records)

display(software_versions)

# Export software inventory
folder = Path("results/Final_Figures")
folder.mkdir(parents=True, exist_ok=True)

software_versions.to_excel(
    folder / "Software_Versions.xlsx",
    index=False
)

software_versions.to_csv(
    folder / "Software_Versions.csv",
    index=False
)

print("Python executable:", sys.executable)
print("Software versions exported successfully.")


# In[ ]:


from pathlib import Path

matches = list(
    Path.home().glob(
        "OneDrive*/ICSSR CODE ARTICLE*/**/ICSSR_Article1_Analysis.ipynb"
    )
)

for file in matches:
    print(file)


# In[ ]:


from pathlib import Path

folders = list(
    Path.home().glob(
        "OneDrive*/**/article1_code"
    )
)

print("Project folders found:", len(folders))

for folder in folders:
    print(folder)

    for file in folder.glob("*.ipynb"):
        print("Notebook:", file.name)


# In[ ]:


import os

if len(folders) == 1:
    os.chdir(folders[0])

print("Current directory:", os.getcwd())

for file in Path.cwd().glob("*.ipynb"):
    print(file.name)


# In[ ]:




