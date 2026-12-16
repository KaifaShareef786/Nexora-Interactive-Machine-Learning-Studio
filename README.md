# NEXORA — Interactive Machine Learning Studio

An interactive academic Machine Learning, Mathematical Foundations, 2D/3D Visualization, and FMCG Stockout Risk Prediction studio built for **MATH 461 (Machine Learning)**.

## Academic Metadata
- **Student:** Kaifa Shareef
- **Roll Number:** BSM-23-26
- **Degree:** BS Mathematics (7th Semester)
- **Course:** Machine Learning (`MATH 461`)
- **Instructor:** Prof. Dr. Imran Javaid
- **Department:** CASPAM, Bahauddin Zakariya University (BZU), Multan
- **Session:** Fall 2026
- **Contact:** kaifashareef634@gmail.com

## Key Capabilities (22 Studio Sections — 100% Dual 2D + Auto-Rotating 3D)
1. **Intelligence Command Centre:** Auto-rotating interactive Three.js 3D neural-tensor centerpiece with Play/Pause and Reset View, studio progress tracker, and direct entry to every lab.
2. **Machine Learning Laboratory (2D + 3D):** AI vs ML vs Deep Learning, Supervised / Unsupervised / Reinforcement Learning (Bellman Value Iteration 2D + 3D terrain), Overfitting vs Underfitting, Bias-Variance Decomposition (2D + 3D U-Valley), Cross-Validation, Feature Engineering, and Hyperparameter Tuning.
3. **Mathematical Foundations (2D + 3D):** KaTeX equations and dual 2D/3D labs for Linear Algebra (2×2/3×3 transformations & eigenvalues), Probability/Bayes/Statistics, Calculus/Gradient Descent, Distance Metrics (Euclidean vs Manhattan), and Loss Functions (MSE, MAE, Huber & 3D non-convex landscape).
4. **Advanced Algorithm Explorer — 11 Live In-Browser Engines (2D + 3D):** Linear Regression, Logistic Regression, K-Nearest Neighbors, Decision Trees, **Random Forest Studio** (OOB error & per-tree voting), Support Vector Machines, Naive Bayes, K-Means Clustering, Principal Component Analysis, **XGBoost (Newton Gradient Boosted Trees)**, and **Neural Networks (MLP with analytic backpropagation)**.
5. **Advanced 2D Visualization Laboratory:** 12 live Plotly.js charts recalculated from scratch on every parameter change.
6. **Advanced 3D Visualization Laboratory:** 10 flagship auto-rotating Three.js WebGL models (3D Decision Space, 3D Linear Regression Plane, 3D Logistic Sigmoid Surface, 3D SVM Hyperplane & Margins, 3D PCA Eigenvectors, 3D K-Means Clusters, 3D Decision Tree / Random Forest + Feature Importance Towers, 3D Animated Neural Network Signal Propagation, 3D Gradient Descent, and 3D PND Stockout Risk Space).
7. **Algorithm Animation Laboratory:** 6 stepwise execution animators with Play, Pause, Step Forward, Step Back, and Reset.
8. **PND Stockout Risk Prediction Capstone (Pak National Distributors, Multan):** Random Forest as the primary and sole selected model, synthetic SKU data input, EDA & correlation analysis, live browser Random Forest risk triage (Low/Medium/High), interactive 9-slider simulator with 2D + 3D risk space, What-If supply/demand shock testing, and reproducible Python `scikit-learn` workflow (`python/train_random_forest.py`).
9. **Interactive Data Science Lab & Model Evaluation Centre (2D + 3D):** Custom CSV upload, missing-value & IQR outlier diagnostics, scaling, feature selection, target selector, live in-browser RF/Tree/Logistic training, custom prediction sliders, 6-model benchmark (including XGBoost & Random Forest), 3D ROC-Threshold Volume & Confusion Towers, and CSV/JSON report exports.
10. **NEXORA AI Learning Assistant & Academic Documentation:** Server-side Express proxy (`/api/nexora-chat`) powered by Gemini when `GEMINI_API_KEY` is configured on the server (with Offline Educational Fallback Mode for static deployments), Visualization Coverage Checklist, and direct GitHub-ready ZIP archive download.

## Data Integrity Notice
All PND stockout datasets (`data/synthetic-demo-data.csv` and `public/data/synthetic-demo-data.csv`) and browser dashboard metrics are **synthetic educational demonstration data**. No confidential Pak National Distributors ERP records are included or fabricated.

## Local Development & GitHub Pages Deployment

```bash
# 1. Install Node dependencies
npm install

# 2. Run Express + Vite development server on port 3000
npm run dev

# 3. Run TypeScript checks, 15 unit tests, and production build
npm run lint
npm test
npm run build
```

### Deploy to GitHub Pages
1. Push this repository to GitHub (`main` branch).
2. In your GitHub repository, open **Settings → Pages** and set **Source** to **GitHub Actions**.
3. The included workflow (`.github/workflows/deploy.yml`) automatically installs dependencies, runs `npm run build`, and deploys `dist/` to GitHub Pages with relative asset paths and `HashRouter` navigation.

### Optional: Run Authentic Python Random Forest Script
```bash
pip install -r python/requirements.txt
python python/train_random_forest.py
```

### Optional: Server-Side Gemini AI Proxy
Copy `.env.example` to `.env` and set `GEMINI_API_KEY` on the server. Never commit real keys or expose them via `VITE_*` client variables. On static hosting (e.g., GitHub Pages), NEXORA AI automatically switches to its clearly labelled Offline Educational Fallback Mode.
