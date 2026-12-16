# Datasets & Data Integrity — NEXORA Interactive Machine Learning Studio

**Student:** Kaifa Shareef (`BSM-23-26`) | **Course:** MATH 461 (Machine Learning) | **Department:** CASPAM, BZU Multan

## 1. Synthetic PND Demonstration Dataset
- **Files:** `data/synthetic-demo-data.csv` and `public/data/synthetic-demo-data.csv`
- **Status:** **Synthetic demonstration dataset** (18 canonical FMCG SKUs `DEMO-SKU-001` through `DEMO-SKU-018`) designed to mirror realistic regional FMCG distribution columns for Pak National Distributors (PND), Multan.
- **Columns:** `sku_id`, `product_name`, `category`, `avg_daily_demand`, `demand_std`, `current_stock`, `in_transit_stock`, `lead_time_days`, `supplier_reliability`, `promotion_active`, `seasonal_index`, `recent_sales_trend`, `stockout_risk_label`.
- **Engineered Features (in both `src/lib/pndEngine.ts` and `python/train_random_forest.py`):**
  - `days_cover = (current_stock + in_transit_stock) / max(1, avg_daily_demand)`
  - `demand_cv = demand_std / max(1, avg_daily_demand)`
  - `inv_pos_ratio = (current_stock + in_transit_stock) / max(1, avg_daily_demand * lead_time_days)`
- **Integrity Guarantee:** These records are strictly synthetic until authorized PND ERP records are provided offline for the Python training workflow.

## 2. Documented Procedural Synthetic Generators (`src/lib/datasets.ts`)
All interactive algorithm labs use deterministic seeded generators (`Mulberry32` + Box-Muller in `src/lib/rng.ts`):
- `makeBlobs` (Gaussian clusters)
- `makeMoons` (non-linear interleaving half-moons)
- `makeCircles` (concentric rings for kernel SVM)
- `makeLinearRegressionData` (1D linear/nonlinear & 2D plane)
- `makeSCurve` / `makeSwissRoll` (3D manifold embeddings)

## 3. User-Uploaded CSV Files
In Section 17 (**Data Science Laboratory**), visitors may upload local `.csv` files. Parsing, missing-value profiling, outlier detection, and scaling occur 100% locally in the browser; uploaded files are never transmitted externally.
