# Organic Solar Cells (OSCs) — PCE Analysis & Leakage-Safe ML Pipeline

An applied Data Science and Machine Learning project for analyzing Organic Solar Cell (OSC) performance and predicting Power Conversion Efficiency (**PCE**) from donor/acceptor electronic properties and molecular descriptors, built with strict leakage prevention and serialization-safe preprocessing.

---

## 🎯 Project Objectives & Methodology

- **Data Quality Diagnostics:** Audit missing values, duplicates, and physical consistency of `PCE` relative to `Voc`, `Jsc`, and `FF`, avoiding the ~37% row loss caused by aggressive row dropping in earlier experiments.
- **Data Leakage Prevention:**
  - Exclude target-revealing or post-measurement device metrics (`Voc`, `Jsc`, `FF`) during training.
  - Use **`GroupKFold`** grouped by `reference` so studies/papers do not leak across training and validation folds.
- **Physics-Informed Feature Engineering:** Derive frontier-orbital and transport proxies (`d_HOMO`, `d_LUMO`, `E_CT_proxy`, `d_LogP`) alongside molecular descriptors (`MolWt`, `LogP`, `TPSA`, `AromaticRings`, `RotatableBonds`, `Heteroatoms`).
- **Serialization-Safe Preprocessing:** Use `SimpleImputer`, `FunctionTransformer` with `iqr_clip` (avoiding notebook-defined custom classes that trigger `PicklingError` with `joblib`), and `OneHotEncoder(handle_unknown="ignore")`.

---

## 🗂️ Repository Structure

```text
solar-panel-performance-analysis/
├── notebooks/                   # EDA, preprocessing, training, and ablation cells
├── cv_results_summary.csv       # GroupKFold summary metrics (MAE, RMSE, R2)
├── solar_pce_rf_pipeline.joblib # End-to-end Pipeline (Preprocessing + RandomForestRegressor)
├── solar_pce_meta.joblib        # Feature column metadata for inference
└── README.md
