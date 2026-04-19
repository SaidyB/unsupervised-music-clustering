# Unsupervised Music Clustering — Spotify Mood Segmentation

> Discovering the emotional DNA of music through unsupervised machine learning on 86,000+ Spotify tracks.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)](https://jupyter.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-green?logo=scikit-learn)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Problem Statement

Streaming platforms like Spotify organize music primarily by **genre** — a label that often fails to capture how a song actually *feels*. A melancholic hip-hop track and an upbeat folk song might share a genre label but live in completely different emotional spaces.

This project uses **unsupervised learning** to discover natural emotional groupings in music, based purely on acoustic features, without any pre-defined mood labels. The result: a data-driven framework for understanding the emotional structure of popular music.

---

## Dataset

**Source:** [Spotify Tracks Dataset — Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)

| Property | Value |
|---|---|
| Records | ~114,000 tracks |
| Genres | 125 |
| Features | 21 columns (audio features + metadata) |
| After cleaning | ~86,000 tracks |

**Key audio features used:**

| Feature | Description |
|---|---|
| `energy` | Perceptual intensity (0–1) |
| `valence` | Emotional positivity (0–1) |
| `danceability` | Rhythmic suitability for dancing (0–1) |
| `acousticness` | Confidence of acoustic sound (0–1) |
| `instrumentalness` | Absence of vocals (0–1) |
| `speechiness` | Presence of spoken words (0–1) |
| `liveness` | Probability of live recording (0–1) |
| `loudness` | Overall volume in dB |
| `tempo` | Beats per minute |
| `key` / `mode` | Harmonic tonality |
| `time_signature` | Rhythmic time signature |

---

## Methodology

```
Raw Data (114k tracks)
       │
       ▼
 Data Cleaning & Outlier Removal
       │
       ▼
 Feature Engineering
 (Log transforms · Circular Encoding · StandardScaler)
       │
       ▼
 EDA — Correlations · Distributions · Russell Plane
       │
       ▼
 VIF Analysis → PCA (80% variance retained)
       │
       ▼
 K-Means Clustering (K selected via 4 metrics)
       │
       ▼
 GMM — Probabilistic soft clustering + entropy analysis
       │
       ▼
 UMAP — 2D visualization of the emotional space
```

### 1. Preprocessing

- Removed duplicates by `track_id` (same song appearing in multiple genres)
- Filtered tracks outside realistic duration range (1–8 minutes)
- Excluded tracks with `loudness > 0 dB` (encoding artifacts)
- Excluded `speechiness > 0.9` (podcasts, audiobooks, spoken content)
- Applied **log(1+x) transformation** to `instrumentalness`, `speechiness`, and `liveness` to correct strong right skew
- Applied **Circular Encoding** (sin/cos) to `key` and `time_signature` to preserve musical adjacency (e.g., C and B are neighbors on the chromatic circle)
- Standardized all features with `StandardScaler` — more robust than MinMaxScaler for distance-based algorithms

### 2. Exploratory Data Analysis

- Correlation heatmap revealed strong redundancy (`energy`–`loudness`: r ≈ 0.75, `acousticness`–`energy`: r ≈ −0.74)
- VIF analysis formally confirmed multicollinearity, justifying PCA
- Valence–Energy scatter plot validated the Russell (1980) circumplex model as an interpretive framework

### 3. Dimensionality Reduction (PCA)

- Retained components explaining **80% of cumulative variance** (typically 8–10 components)
- Analyzed loadings to interpret each principal component semantically

### 4. Clustering — K-Means

- Used `MiniBatchKMeans` for efficiency on 86k records
- K selected by converging 4 metrics simultaneously:
  - Elbow method (inertia)
  - Silhouette coefficient (higher = better separation)
  - Davies-Bouldin index (lower = more compact clusters)
  - Calinski-Harabasz index (higher = better defined clusters)
- Interpreted clusters in **original feature space** (not PCA space) for meaningful profiles

### 5. Probabilistic Clustering — GMM

- Applied Gaussian Mixture Models as a complementary approach
- K selected via BIC (Bayesian Information Criterion)
- Each song gets a **probability vector** across all clusters (soft assignment)
- **Entropy analysis** identifies songs with hybrid emotional profiles
- Concordance matrix compares K-Means vs GMM cluster assignments

### 6. Visualization — UMAP

- UMAP projection of the PCA-reduced space into 2D
- Colored by cluster ID and by valence independently
- Validates whether clusters form coherent "islands" in the acoustic space

---

## Key Results

### Emotional Clusters Discovered

| Cluster | Mood Profile | Dominant Genres |
|---|---|---|
| **Cluster 0** | Warm & Danceable — moderate energy, high positivity, acoustic warmth | Pop acoustic, Folk, Soul |
| **Cluster 1** | Intense & Electronic — maximum energy, high loudness, low acousticness | Metal, EDM, Hard Rock |
| **Cluster 2** | Energetic & Dynamic — balanced energy and danceability, neutral valence | Pop Electronic, Dance, Hip-hop |
| **Cluster 3** | Melancholic & Introspective — lowest energy and valence, highest acousticness | Jazz, Classical, Ambient |
| **Cluster 4** | Reflective & Expressive — high speechiness, moderate-low valence | Rap, Spoken Word, Singer-songwriter |

### Valence–Energy (Russell Model) Mapping

The cluster centroids map cleanly onto the circumplex model of emotion:

```
High Energy │  Intense / Aggressive    │  Happy / Euphoric
            │       Cluster 1          │    Clusters 2, 0
────────────┼──────────────────────────┼────────────────────
Low  Energy │  Sad / Melancholic        │  Calm / Relaxing
            │       Cluster 3          │    Cluster 3, 4
            └─────────────────────────────────────────────→
                   Low Valence              High Valence
```

### GMM Highlights

- ~X% of tracks have a dominant cluster probability > 0.9 (emotionally unambiguous)
- Tracks with high entropy (ambiguous mood) are musically versatile — ideal for multi-mood playlists
- Strong concordance between K-Means and GMM on the most distinct clusters

---

## Visualizations

| Visualization | What It Shows |
|---|---|
| **Correlation heatmap** | Redundancy between audio features; justifies PCA |
| **Skewness histograms** | Distribution shape before/after log transformation |
| **PCA Scree Plot** | Variance explained per component; used to select K |
| **PCA Loadings** | Which features define each principal component |
| **Radar chart** | Normalized acoustic profile of each cluster |
| **Russell plane** | Cluster centroids on the Valence–Energy circumplex |
| **Genre heatmap** | % of top genres per cluster (external validation) |
| **UMAP scatter** | 2D projection of the full acoustic space, colored by cluster and valence |
| **GMM entropy histogram** | Distribution of emotional ambiguity across all songs |
| **K-Means vs GMM matrix** | Concordance between hard and soft clustering assignments |

---

## Technologies

| Category | Tools |
|---|---|
| **Data manipulation** | pandas, numpy |
| **Visualization** | matplotlib, seaborn |
| **Statistical analysis** | scipy (skew), statsmodels (VIF) |
| **Machine learning** | scikit-learn (PCA, StandardScaler, MiniBatchKMeans, GaussianMixture, silhouette, Davies-Bouldin) |
| **Dimensionality reduction** | umap-learn |
| **Environment** | Jupyter Notebook / Google Colab |

---

## How to Run

### Option A — Google Colab (recommended for teams)

1. Upload `dataset.csv` to your Google Drive (or add a shortcut from the shared folder)
2. Open `notebooks/colab/spotify_clustering_colab.ipynb` in [Google Colab](https://colab.research.google.com)
3. Run the Drive mounting cell and authorize when prompted
4. If your file is in a subfolder, update `DRIVE_PATH` in cell 3 accordingly
5. Run all cells in order (`Runtime → Run all`)

### Option B — Local environment

```bash
git clone https://github.com/your-username/unsupervised-music-clustering.git
cd unsupervised-music-clustering

pip install -r requirements.txt

# Place dataset.csv in the data/ folder
jupyter notebook notebooks/spotify_clustering.ipynb
```

**Dependencies:**

```bash
pip install pandas numpy matplotlib seaborn scikit-learn umap-learn statsmodels scipy
```

> **Note:** The raw dataset (`dataset.csv`, ~20 MB) is not included in this repository due to size. Download it from [Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) and place it in the `data/` folder.

---

## Project Structure

```
unsupervised-music-clustering/
├── notebooks/
│   ├── spotify_clustering.ipynb         # Main notebook — run locally
│   └── colab/
│       └── spotify_clustering_colab.ipynb   # Colab version (Drive mounting)
├── data/
│   └── .gitkeep                         # Placeholder — dataset not tracked
├── images/                              # Exported visualizations
│   ├── pca_scree_plot.png
│   ├── umap_clusters.png
│   ├── radar_chart.png
│   └── russell_plane.png
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Conclusions

- **Audio features are meaningful**: Unsupervised learning on Spotify features reliably recovers emotionally coherent groupings without any mood labels, validating the hypothesis that acoustic properties encode emotional content.
- **Valence and energy are the primary emotional axes**: The clusters align with the Russell (1980) circumplex model, confirming these two dimensions as the strongest discriminators of musical mood.
- **Genre ≠ Mood**: The external validation with `track_genre` shows that emotional clusters cross genre boundaries — a "melancholic" cluster includes both classical and folk, while an "intense" cluster spans metal and EDM.
- **GMM reveals emotional ambiguity**: A significant portion of songs have hybrid emotional profiles (high entropy), which is musically meaningful and useful for recommendation systems that need versatile tracks.
- **UMAP confirms structure**: The 2D projection shows non-random spatial organization, with valence forming a continuous gradient across the acoustic space.

### Limitations

- Audio features alone do not capture lyrics, which can contradict the sonic mood (happy-sounding songs with sad lyrics)
- Spotify's feature calculations are proprietary and may not perfectly reflect human perception
- NLP integration on lyrics is a natural next step for a more complete mood classification system

---

## Authors

Fernando Novoa Salazar · Eduar Mauricio Méndez Méndez · Leticia Martínez Sánchez · Saidy Julieth Bonilla Cachaya

*Data Mining 2026-1 — Universidad Nacional de Colombia, Faculty of Engineering*
*Advisor: Prof. Elizabeth León Guzmán*
