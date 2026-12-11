# MovieLens Recommender System (27.7M Ratings)

End-to-end collaborative filtering benchmark developed for the **Analysis of Customer Data** course in the MSc Data Science and Society program at Tilburg University (project grade: **9.5/10**).

Using the full MovieLens dataset (**27,753,444 ratings**, **283,228 users**, **53,889 movies**), this project evaluates five baselines, neighborhood-based collaborative filtering (`KNNWithMeans`), and matrix factorization (`SVD`) under 5-fold cross-validation across nested film-based samples up to **17.05M ratings**.

## Key Results

### 1. Model Comparison on Top-300 Films (9.36M Ratings, 5-Fold CV)

| Algorithm | Test RMSE | Train RMSE | Train–Test Gap |
|---|---:|---:|---:|
| **SVD (best tuned)** | **0.7965** | 0.6270 | 0.1694 |
| **KNNWithMeans (best tuned, item-based)** | **0.8252** | 0.7522 | 0.0730 |
| BaselineOnly | 0.8508 | 0.8357 | 0.0151 |
| UserMean | 0.9133 | 0.8807 | 0.0326 |
| ItemMean | 0.9332 | 0.9332 | 0.0000 |
| GlobalMean | 0.9955 | 0.9955 | 0.0000 |
| NormalPredictor | 1.3436 | 1.3439 | -0.0003 |

### 2. Multi-Size Scaling Analysis (4.75M → 17.05M Ratings, 5-Fold CV)

| Sample | Ratings | Unique Users | Coverage | BaselineOnly RMSE | KNN (best) RMSE | SVD (best) RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Top-100 films | 4,750,245 | 236,818 | 17.12% | 0.8415 | 0.8254 | **0.7995** |
| Top-300 films | 9,357,976 | 250,574 | 33.72% | 0.8508 | 0.8252 | **0.7965** |
| Top-1000 films | 17,051,401 | 280,514 | 61.44% | 0.8654 | 0.8287 | **0.7959** |

## Technical Highlights

- **Distribution audit:** Chi-square goodness-of-fit tests (`p < 0.001` across all three samples) quantify how popular-film subsets skew toward higher ratings compared to the full long-tail dataset.
- **Scalability & memory trade-off:** Demonstrated empirically why user-based KNN fails at scale (`MemoryError` requiring ~403 GiB for a `232,617 × 232,617` similarity matrix), motivating item-based `KNNWithMeans` (`k=40`, `min_k=3`, `MSD`).
- **Systematic tuning & validation:** Tuned `SVD` via a 180-fit 5-fold `GridSearchCV` (36 configurations) on Top-100 (`n_factors=50`, `n_epochs=30`, `lr_all=0.005`, `reg_all=0.02`) and confirmed hyperparameter transfer on Top-300 (`0.7965`) and Top-1000 (`0.7959`).
- **Overfitting & scaling insights:** Only `SVD` continued improving as data grew from 4.75M to 17.05M ratings, whereas `KNNWithMeans` plateaued/degraded slightly as thinner users entered the Top-1000 sample and `BaselineOnly` degraded due to higher rating variance in less popular titles.

## Repository Contents

- `movielens_recommender_system.ipynb` — Fully executed notebook (`30/31` code cells executed, zero errors) including EDA, chi-square tests, 5 baselines, KNN & SVD hyperparameter tuning, 5-fold CV tables, and scaling plots.
- `requirements.txt` — Python dependencies.

## Setup & Reproduction

Raw MovieLens CSV files (`MovieLens-Ratings.csv` and generated sample CSVs) are excluded via `.gitignore` due to size (~750 MB). To re-run the notebook locally:

```bash
pip install -r requirements.txt
# Place MovieLens ratings CSV in the project root as MovieLens-Ratings.csv
jupyter notebook movielens_recommender_system.ipynb
```

## Authors

Furkan Öncü, Athaya Kyla Nadhifa, Alesia Lybeshari (Tilburg University, Spring 2026)
