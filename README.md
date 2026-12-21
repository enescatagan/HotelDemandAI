# HotelDemandAI

End-to-end machine learning suite built on real Portuguese hotel booking demand data (*City Hotel* — 79,330 raw records, 50,241 deduplicated bookings after cleaning). The workflow connects three hospitality revenue-management tasks into a single pipeline: **customer segmentation**, **booking cancellation prediction**, and **dynamic room pricing (ADR regression)**.

## Executive Summary of Results

| Application | Task Type | Best / Selected Model | Key Metric(s) |
| :--- | :--- | :--- | :--- |
| **1. Customer Segmentation** | Unsupervised Clustering | Tuned `KMeans` (`k = 4`, PCA-reduced) | Silhouette Score: `0.45` (4 actionable segments) |
| **2. Cancellation Prediction** | Binary Classification | Soft `VotingClassifier` (`RandomForest` + `LightGBM`) | Accuracy: `97.06%` · ROC-AUC: `0.9963`\* |
| **3. Dynamic Pricing (ADR)** | Regression | Tuned `RandomForestRegressor` (`BayesSearchCV`) | $R^2$: `0.8446` · MSE: `195.90` (RMSE ≈ `€14.00`) |

> \* **Methodological Note:** In this v1 notebook, feature selection and SMOTE oversampling were applied prior to the train/test split, making the reported cancellation metrics optimistic due to data leakage. Refactoring the classification workflow into a leak-free `imblearn` cross-validation pipeline is the primary item on the v2 roadmap below.

## Data Engineering & EDA Pipeline

- **Source Data:** Based on Antonio, Almeida, & Nunes (2019), [*Hotel Booking Demand Datasets*](https://www.sciencedirect.com/science/article/pii/S2352340918315191) (`H1.csv`: Resort Hotel, 40,060 rows; `H2.csv`: City Hotel, 79,330 rows). Modeling focuses on the larger City Hotel dataset.
- **Data Cleaning & Feature Engineering:** Trimmed whitespace inconsistencies, imputed missing values, removed outliers and 24,866 duplicate rows (`50,241` final records), reduced high-cardinality columns (`Country`, `Agent`, `Company`, stay lengths), and engineered domain features including `TotalStay`, `LoyaltyScore`, `OccupancyCategory`, and `SpendingPerPerson`.
- **Skewness Handling:** Applied log transformation to `SpendingPerPerson` (`skew: 1.35 → 0.35`) and Box-Cox transformation to `LeadTime` (`skew: 1.35 → -0.13`).
- **Statistical EDA:** Numerical correlation heatmaps, Cramér's V association matrices for categorical features, and behavioral breakdowns across lead time, ADR, special requests, and booking channels.

---

## Application Details

### 1. Customer Segmentation (Unsupervised)
Encoded and scaled behavioral features were projected via PCA and benchmarked across 5 clustering algorithms:

| Algorithm | Clusters | Silhouette Score | Decision |
| :--- | :---: | :---: | :--- |
| `KMeans` (tuned via `RandomizedSearchCV`) | 4 | `0.45` | **Selected** (balanced, actionable segments) |
| `MeanShift` (`bandwidth=2.97`) | 2 | `0.59` | Too coarse for marketing segmentation |
| `DBSCAN` (`eps=1`) | Density-based | `0.54` | Unbalanced cluster granularity |
| `AgglomerativeClustering` (Ward) | 4 | `0.42` | Lower separation than K-Means |
| `GaussianMixture` (EM) | 4 | `0.30` | Lowest separation |

**Discovered Customer Profiles** (appended as `cluster_id` for downstream models):
- **Cluster 0 (`8,425` bookings):** Local short-term weekday couples via offline TA/TO (median ADR `€85`).
- **Cluster 1 (`25,580` bookings):** European couples booking digitally via Online TA (median ADR `€119`).
- **Cluster 2 (`2,522` bookings):** Solo corporate/business travelers with the highest spending per person (median ADR `€80`).
- **Cluster 3 (`13,714` bookings):** Long-stay European leisure tourists (median ADR `€101.88`).

![Clustering Comparison](images/clustering_silhouette_comparison.png)
![Customer Segments](images/customer_segments.png)

### 2. Booking Cancellation Prediction (Classification)
- **Feature Selection:** Top 34 features capturing 90% cumulative Random Forest importance (including `cluster_id`).
- **Class Balancing:** Addressed `69.5% / 30.5%` target imbalance with SMOTE.
- **Model Benchmark & Tuning:** Tuned `RandomForestClassifier` (`BayesSearchCV` + `GridSearchCV`: `96.75%` accuracy) and `LGBMClassifier` (`BayesSearchCV`: `96.77%` accuracy) outperformed `LogisticRegression` (`91.62%`) and `GradientBoosting` (`94.81%`). Combining tuned RF and LightGBM in a soft `VotingClassifier` achieved `97.06%` accuracy and `0.9963` ROC-AUC.

![Cancellation Prediction Comparison](images/cancellation_model_comparison.png)

### 3. Dynamic Pricing — ADR Prediction (Regression)
- **Feature Selection:** Top 20 features capturing 90% cumulative importance (`Adults`, `ArrivalDateWeekNumber`, room types, `LeadTime`, `cluster_id`, market segments).
- **Model Comparison (Test Set, `10,049` bookings):**

| Model | MSE | $R^2$ |
| :--- | :---: | :---: |
| **`RandomForestRegressor` (`BayesSearchCV` Tuned)** | **`195.90`** | **`0.8446`** |
| `RandomForestRegressor` (Baseline) | `200.69` | `0.8408` |
| `XGBRegressor` | `208.29` | `0.8348` |
| `GradientBoostingRegressor` | `296.46` | `0.7648` |
| `PolynomialRegression` | `336.68` | `0.7329` |
| `DecisionTreeRegressor` | `362.10` | `0.7127` |
| `LinearRegression` / `Ridge` | `489.36` | `0.6118` |
| `Lasso` | `661.36` | `0.4753` |

![Dynamic Pricing R2 Comparison](images/dynamic_pricing_r2_comparison.png)

---

## Project Structure

```text
HotelDemandAI/
├── data/                       # Raw datasets (H1, H2), ISO country codes, and reference paper
├── images/                     # Exported evaluation & segmentation charts
├── notebooks/
│   ├── main.ipynb              # End-to-end EDA, segmentation, classification & pricing workflow
│   └── prep/                   # Modular preprocessing and segmentation notebooks
├── requirements.txt            # Core Python dependencies
├── LICENSE
└── README.md
```

> **Note:** Trained `.pkl` artifacts are generated locally under `models/` when running `notebooks/main.ipynb` and are excluded from version control to keep the repository lightweight.

## Installation & Usage

```bash
git clone https://github.com/enescatagan/HotelDemandAI.git
cd HotelDemandAI
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook notebooks/main.ipynb
```

## Known Limitations & Roadmap (v2)

- **Eliminate Classification Data Leakage:** Move SMOTE and feature selection strictly inside a Scikit-learn / `imblearn` `Pipeline` fitted only on training folds, and evaluate with time-aware validation splits (`2015–2016` train → `2017` test).
- **Modularize Production Pipelines:** Extract preprocessing and model inference into reusable `src/` Python modules so raw reservation inputs can be scored directly without manual preprocessing.
- **Extend Evaluation to Resort Hotel (`H1.csv`):** Compare cross-property generalization between Lisbon (City) and Algarve (Resort) demand patterns.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.