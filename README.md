# HotelDemandAI

End-to-end, machine learning suite built on real Portuguese hotel booking demand data (*City Hotel — Lisbon* `H2.csv`: 79,330 raw records → 52,316 clean bookings; *Resort Hotel — Algarve* `H1.csv`: 40,060 raw records → 33,264 clean bookings).

The workflow connects three hospitality revenue-management tasks under strict **pre-booking availability** constraints and **chronological out-of-time validation (`2015–2016` train → `2017` test)**:
1. **Customer Segmentation** (unsupervised, target-free personas)
2. **Booking Cancellation Prediction** (fold-isolated classification + revenue-driven threshold optimization + SHAP)
3. **Dynamic Room Pricing — ADR Regression** (two-stage residual boosting engineered for YoY price inflation + SHAP)

---

## Executive Summary (2017 Out-of-Time Test Results)

| Application | Champion Pipeline (v2) | City Hotel (`H2`, 2017 Test) | Resort Hotel (`H1`, 2017 Refit) |
| :--- | :--- | :--- | :--- |
| **1. Customer Segmentation** | `PowerTransform + OHE + PCA(5) + KMeans(k=4)` (Train-Only, Target-Free) | `Silhouette = 0.3168` · `DBI = 1.1311` (4 stable personas) | Reusable train-only transformer inside downstream pipelines |
| **2. Cancellation Prediction** | `Tuned LightGBM + Leak-Free SMOTE` (`imblearn` Pipeline) | `ROC-AUC = 0.8294` · `PR-AUC = 0.6994` · `Brier = 0.1668`<br>OOF `t=0.37`: **+€346.9K** net retention lift | `ROC-AUC = 0.8447` · `PR-AUC = 0.6773` · `Accuracy = 79.32%` |
| **3. Dynamic Pricing (ADR)** | `Two-Stage Full Ridge + Detrended XGBoost` | **`R² = 0.7698`** · `MAE = €14.73` · `RMSE = €20.34` · `MAPE = 15.94%` | **`R² = 0.8978`** · `MAE = €16.72` · `RMSE = €22.34` |

### Key Engineering
- **Zero-Leakage Boundary:** Excluded all post-booking fields (`ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`) and moved every data-dependent step (`PowerTransformer`, `StandardScaler`, `OneHotEncoder`, `PCA`, `KMeans`, `SMOTE`) strictly inside training folds.
- **Temporal Concept Drift Quantified:** Between `2015–2016` and `2017`, City Hotel mean ADR rose **+15.8%** (`€106.81 → €123.66`) and cancellation rates climbed **+6.25 pp** (`28.09% → 34.34%`). Evaluating the exact same leak-free LightGBM classifier on a random 80/20 split vs. chronological `2017` test demonstrates a **-0.059 ROC-AUC** temporal drift gap (`0.8846 → 0.8259`).
- **Solving Tree Extrapolation Failure:** Pure tree ensembles collapsed on `2017` pricing (`RandomForest R² = 0.2880`, `LightGBM R² = 0.5267`, `XGBoost R² = 0.5425`). Decoupling controlled linear YoY inflation (`Stage 1 Ridge`: **+€19.81/year**) from time-invariant non-linear residual interactions (`Stage 2 XGBoost`) lifted `2017` out-of-time **`R²` to `0.7698`** (`-29.1%` RMSE vs. standard XGBoost).

---

## Application Details

### 1. Customer Segmentation (Train-Only, Target-Free)
Pre-booking behavioral and demographic features (excluding `IsCanceled` and `ADR`) were transformed with `PowerTransformer(yeo-johnson)`, `StandardScaler`, `OneHotEncoder(min_frequency=0.01)`, and `PCA(n_components=5)` fitted exclusively on `2015–2016` bookings.

- **Out-of-Time Stability:** Projecting unseen `2017` reservations without refitting improved both geometric metrics (`Silhouette: 0.2838 → 0.3168`, `Davies-Bouldin: 1.2461 → 1.1311`).
- **Discovered Guest Personas** (embedded via fold-isolated `ClusterFeatureTransformer` into downstream models):
  - **Cluster 0 — Short-Horizon Domestic (`30.7%` train):** Local guests booking ~15 days ahead for 2-night stays (`Median ADR €98.10`, cancel rate `22.7%`).
  - **Cluster 1 — Advance European Leisure (`55.0%` train):** European couples booking ~69 days ahead for 4-night stays via Online TA (`Median ADR €99.00`, cancel rate `31.4%`).
  - **Cluster 2 — Last-Minute Corporate (`5.9%` train):** Solo domestic business travelers booking ~6 days ahead (`Median ADR €78.00`, lowest cancel rate `17.1%`).
  - **Cluster 3 — Premium Leisure Families (`8.3%` train):** European families (`100%` with children) paying the highest rates (`Median ADR €143.62`) with the highest cancellation risk (`33.5%`).

![Customer Segments v2](images/v2_customer_segments.png)

---

### 2. Booking Cancellation Prediction & Revenue Impact
Benchmarked `LogisticRegression`, `RandomForest`, `LightGBM`, `XGBoost`, and a soft `VotingClassifier` across native class weighting (`scale_pos_weight`) and fold-isolated `SMOTE`.

- **Champion Model:** `Tuned LightGBM + Leak-Free SMOTE` achieved the highest `2017` ranking and calibration performance (`ROC-AUC = 0.8294`, `PR-AUC = 0.6994`, `Brier = 0.1668`).
- **OOF Threshold Optimization (Locked Strictly on `2015–2016`):** Under a conservative retention policy (`€10` outreach cost, `20%` save rate on `ADR × TotalStay`):

| Operating Policy (Locked on Train OOF) | Threshold | Flagged Bookings | Recall | Precision | Accuracy | 2017 Net Revenue Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Default Cutoff | `0.50` | `26.2%` | `52.8%` | `69.2%` | `75.7%` | `€303,973` |
| **OOF F1-Optimal (Balanced Production)** | **`0.37`** | **`31.9%`** | **`61.7%`** | **`66.3%`** | **`76.1%`** | **`€346,874 (+€42.9K)`** |
| OOF Revenue-Optimal (Automated Nudge) | `0.14` | `60.2%` | `90.6%` | `51.7%` | `67.7%` | `€455,616` |

- **Explainability (TreeSHAP):** Top cancellation risk escalators are `Agent_9`, `CountryGroup_National`, and `LeadTime`; strongest commitment signals reducing cancellation risk are `TotalOfSpecialRequests` and `RequiredCarParkingSpaces`.

![Cancellation Evaluation v2](images/v2_cancellation_evaluation.png)
![Cancellation SHAP Summary](images/v2_cancellation_shap.png)

---

### 3. Dynamic Pricing — ADR Prediction (Two-Stage Residual Boosting)

| Model (2015–2016 Train → 2017 Out-of-Time Test) | CV `R²` | Test 2017 `MAE (€)` | Test 2017 `RMSE (€)` | Test 2017 `R²` | Test 2017 `MAPE (%)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Two-Stage Full Ridge + XGBoost`** | `0.8211` | **`14.73`** | **`20.34`** | **`0.7698`** | **`15.94%`** |
| `Two-Stage Full Ridge + LightGBM` | `0.8179` | `14.80` | `20.49` | `0.7664` | `16.11%` |
| `Ridge Regression` | `0.6576` | `15.95` | `21.80` | `0.7356` | `17.01%` |
| `XGBoost Regressor` | `0.8458` | `22.31` | `28.68` | `0.5425` | `22.74%` |
| `LightGBM Regressor` | `0.8388` | `23.16` | `29.17` | `0.5267` | `24.38%` |
| `RandomForest Regressor` | `0.8344` | `29.14` | `35.78` | `0.2880` | `31.10%` |

- **SHAP Validation of Segmentation:** In Stage 2 residual TreeSHAP analysis, non-linear rate adjustments are led by `LeadTime` (`±€3.04`), `Adults` (`±€1.88`), `TotalGuests` (`±€1.73`), cyclical seasonality (`ArrivalWeekSin/Cos`), and our target-free unsupervised persona **`cluster_id_C0` (`±€0.67`, Top 9)**.

![Dynamic Pricing Evaluation v2](images/v2_dynamic_pricing_evaluation.png)
![Dynamic Pricing SHAP Summary](images/v2_dynamic_pricing_shap.png)

---

### 4. Cross-Property Generalization (`H1.csv` — Resort Hotel)
Testing the City Hotel (`H2`) champion pipelines directly on Algarve Resort Hotel (`H1`, `2017` test) vs. refitting the identical architectures on `H1 (2015–2016)` confirms that **the architectures generalize strongly across hospitality archetypes, while weights and thresholds should be fitted per property**:
- **Cancellation (`2017` Test):** Zero-shot `ROC-AUC = 0.7596` → Property refit **`ROC-AUC = 0.8447`** (`Accuracy = 79.32%`).
- **Dynamic Pricing (`2017` Test):** Zero-shot `MAE = €47.17` (`R² = 0.3867`) → Property refit **`MAE = €16.72`** (**`R² = 0.8978`**, `-64.6%` error reduction).

![Cross-Property Benchmark v2](images/v2_cross_property_benchmark.png)

---

## Project Structure

```text
HotelDemandAI/
├── data/                       # Raw datasets (H1, H2), ISO country codes, and reference paper
├── images/                     # Exported evaluation, segmentation, SHAP & benchmark charts
├── notebooks/
│   ├── main.ipynb              # End-to-end leak-free workflow & raw reservation inference demo
│   └── prep/                   # Legacy exploratory preprocessing notebooks (scheduled for src/ refactor)
├── requirements.txt            # Python dependencies
├── LICENSE
└── README.md
```

> **Note:** Trained `.joblib` pipeline artifacts are generated locally under `models/` when running `notebooks/main.ipynb` and are excluded from version control.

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


## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.