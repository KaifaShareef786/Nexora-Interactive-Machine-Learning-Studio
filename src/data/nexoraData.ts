/**
 * Central NEXORA Academic Metadata, 22-Section Navigation Registry,
 * Mathematical Formula Library, Glossary, and Synthetic PND Dataset.
 *
 * Student: Kaifa Shareef (BSM-23-26) | BS Mathematics, 7th Semester
 * Course: Machine Learning (MATH 461) | Prof. Dr. Imran Javaid
 * Department: CASPAM, Bahauddin Zakariya University (BZU), Multan | Fall 2026
 */

export const ACADEMIC_INFO = {
  projectTitle: 'NEXORA — Interactive Machine Learning Studio',
  shortTitle: 'NEXORA',
  studentName: 'Kaifa Shareef',
  rollNumber: 'BSM-23-26',
  degree: 'BS Mathematics',
  semester: '7th Semester',
  course: 'Machine Learning',
  courseCode: 'MATH 461',
  instructor: 'Prof. Dr. Imran Javaid',
  department: 'CASPAM (Centre for Advanced Studies in Pure and Applied Mathematics)',
  departmentShort: 'CASPAM',
  university: 'Bahauddin Zakariya University (BZU), Multan',
  session: 'Fall 2026',
  websiteUrl: 'https://nexora-interactive-machine-learning-studio.ai.studio/',
  capstoneTitle: 'PND Stockout Risk Prediction (Pak National Distributors, Multan)',
  capstonePrimaryAlgorithm: 'Random Forest Classifier',
} as const;

export type StudioGroup =
  | 'Command Centre'
  | 'ML & Math Labs'
  | 'Algorithm Explorer'
  | 'Visual & 3D Studios'
  | 'PND Capstone & Data'
  | 'AI & Academic';

export interface StudioSection {
  id: string;
  number: number;
  title: string;
  shortTitle: string;
  path: string;
  group: StudioGroup;
  summary: string;
  keywords: string[];
}

export const STUDIO_SECTIONS: StudioSection[] = [
  {
    id: 'home',
    number: 1,
    title: 'Intelligence Command Centre',
    shortTitle: 'Command Centre',
    path: '/',
    group: 'Command Centre',
    summary: '3D scientific visual centerpiece, studio overview, live metrics, and direct entry to ML labs and PND project.',
    keywords: ['home', 'nexora', 'command', '3d', 'overview', 'kaifa shareef'],
  },
  {
    id: 'ml-intro',
    number: 2,
    title: 'Introduction to AI & Machine Learning',
    shortTitle: 'AI & ML Fundamentals',
    path: '/ml-lab/intro',
    group: 'ML & Math Labs',
    summary: 'Foundations of AI vs ML, learning paradigms, data-to-model pipeline, and interactive hypothesis fitting.',
    keywords: ['ai', 'machine learning', 'fundamentals', 'introduction', 'hypothesis'],
  },
  {
    id: 'ml-paradigms',
    number: 3,
    title: 'Supervised, Unsupervised & Reinforcement Learning',
    shortTitle: 'Learning Paradigms',
    path: '/ml-lab/paradigms',
    group: 'ML & Math Labs',
    summary: 'Classification, regression, clustering, dimensionality reduction, and interactive MDP/Q-learning gridworld.',
    keywords: ['supervised', 'unsupervised', 'reinforcement', 'classification', 'regression', 'rl'],
  },
  {
    id: 'ml-generalization',
    number: 4,
    title: 'Training, Generalization, Bias-Variance & CV',
    shortTitle: 'Bias-Variance & CV',
    path: '/ml-lab/generalization',
    group: 'ML & Math Labs',
    summary: 'Train/test split, overfitting vs underfitting, bias-variance decomposition, k-fold CV, preprocessing & feature engineering.',
    keywords: ['overfitting', 'underfitting', 'bias', 'variance', 'cross validation', 'preprocessing', 'feature engineering'],
  },
  {
    id: 'math-linalg',
    number: 5,
    title: 'Mathematical Foundations — Linear Algebra',
    shortTitle: 'Linear Algebra',
    path: '/math/linear-algebra',
    group: 'ML & Math Labs',
    summary: 'Vectors, matrices, matrix multiplication, linear transformations, determinants, and eigenvalues/eigenvectors.',
    keywords: ['linear algebra', 'vectors', 'matrices', 'matrix multiplication', 'eigenvalues', 'determinant'],
  },
  {
    id: 'math-prob',
    number: 6,
    title: 'Probability Theory, Bayes & Statistics',
    shortTitle: 'Probability & Statistics',
    path: '/math/probability-stats',
    group: 'ML & Math Labs',
    summary: 'Conditional probability, interactive Bayes theorem updater, mean/median/variance, covariance, and correlation.',
    keywords: ['probability', 'bayes', 'conditional', 'statistics', 'mean', 'median', 'variance', 'covariance', 'correlation'],
  },
  {
    id: 'math-calc',
    number: 7,
    title: 'Calculus, Gradients, Optimization & Metrics',
    shortTitle: 'Calculus & Metrics',
    path: '/math/calculus-optimization',
    group: 'ML & Math Labs',
    summary: 'Derivatives, partial derivatives, gradient vectors, gradient descent convergence, and Euclidean vs Manhattan distances.',
    keywords: ['calculus', 'derivative', 'gradient', 'partial', 'optimization', 'euclidean', 'manhattan', 'distance'],
  },
  {
    id: 'algo-regression',
    number: 8,
    title: 'Algorithm Explorer — Regression & Gradient Descent',
    shortTitle: 'Regression & GD',
    path: '/algorithms/regression',
    group: 'Algorithm Explorer',
    summary: 'Linear Regression (OLS & Ridge), Logistic Regression (MLE + Sigmoid), and Gradient Descent optimizer workbench.',
    keywords: ['linear regression', 'logistic regression', 'gradient descent', 'ols', 'sigmoid'],
  },
  {
    id: 'algo-rf',
    number: 9,
    title: 'Random Forest & Decision Trees Studio',
    shortTitle: 'Random Forest Studio',
    path: '/algorithms/random-forest',
    group: 'Algorithm Explorer',
    summary: 'Deep dive into CART Decision Trees and Random Forest ensembles — primary algorithm for PND Stockout Risk Prediction.',
    keywords: ['random forest', 'decision tree', 'gini', 'entropy', 'bagging', 'bootstrap', 'oob', 'pnd'],
  },
  {
    id: 'algo-class-cluster',
    number: 10,
    title: 'Classification, Boosting, Neural Net, Clustering & PCA Explorer',
    shortTitle: 'SVM, kNN, NB, XGB, MLP, k-Means, PCA',
    path: '/algorithms/classification-clustering',
    group: 'Algorithm Explorer',
    summary: 'Interactive 2D + Auto-Rotating 3D engines for SVM, kNN, Naive Bayes, K-Means, PCA, XGBoost (Newton Boosting), and Neural Networks (MLP).',
    keywords: ['svm', 'knn', 'naive bayes', 'kmeans', 'pca', 'xgboost', 'neural network', 'mlp', 'clustering', 'hyperplane'],
  },
  {
    id: 'viz-2d',
    number: 11,
    title: 'Advanced 2D Visualization Laboratory',
    shortTitle: '2D Visualization Lab',
    path: '/viz-2d',
    group: 'Visual & 3D Studios',
    summary: 'All 12 interactive 2D Plotly charts recalculated live: regressions, trees, RF, SVM, k-Means, PCA, confusion matrix, heatmap, importance, loss & GD.',
    keywords: ['2d', 'plotly', 'charts', 'visualization', 'heatmap', 'confusion matrix', 'feature importance'],
  },
  {
    id: 'viz-3d',
    number: 12,
    title: 'Advanced 3D Visualization Laboratory',
    shortTitle: '3D Visualization Lab',
    path: '/viz-3d',
    group: 'Visual & 3D Studios',
    summary: '10 flagship auto-rotating Three.js WebGL models: Decision Space, 3D Linear/Logistic, SVM Hyperplane, PCA, k-Means, RF Tree, Animated Neural Net, GD & PND Stockout.',
    keywords: ['3d', 'threejs', 'webgl', 'manifold', 'neural network', 'hyperplane', 'spatial', 'auto-rotate'],
  },
  {
    id: 'animations',
    number: 13,
    title: 'Algorithm Animation Laboratory',
    shortTitle: 'Animation Lab',
    path: '/animations',
    group: 'Visual & 3D Studios',
    summary: 'Step-by-step Play/Pause/Reset/Step animations for Random Forest, Decision Tree, k-Means, Gradient Descent, SVM, and PCA.',
    keywords: ['animation', 'stepwise', 'play', 'pause', 'random forest', 'kmeans', 'gradient descent'],
  },
  {
    id: 'pnd-project',
    number: 14,
    title: 'PND Stockout Risk — Project Overview & Data',
    shortTitle: 'PND Project & Data',
    path: '/pnd-project',
    group: 'PND Capstone & Data',
    summary: 'Pak National Distributors (Multan) FMCG Stockout Risk Prediction: problem framing, synthetic SKU input, EDA & correlation analysis.',
    keywords: ['pnd', 'pak national distributors', 'multan', 'fmcg', 'stockout', 'data input', 'synthetic'],
  },
  {
    id: 'pnd-dashboard',
    number: 15,
    title: 'PND Stockout Risk — Random Forest Dashboard',
    shortTitle: 'PND RF Dashboard',
    path: '/pnd-dashboard',
    group: 'PND Capstone & Data',
    summary: 'Live Random Forest ensemble predictions, Low/Medium/High risk triage, feature importance, business recommendations & Python workflow.',
    keywords: ['pnd dashboard', 'random forest', 'risk classification', 'inventory', 'business benefits', 'python'],
  },
  {
    id: 'simulator',
    number: 16,
    title: 'Interactive ML Stockout Simulator',
    shortTitle: 'ML Simulator',
    path: '/simulator',
    group: 'PND Capstone & Data',
    summary: 'Live prediction playground with SKU feature sliders, Random Forest vote probability, and transparent factor-contribution breakdown.',
    keywords: ['simulator', 'playground', 'sliders', 'risk prediction', 'live demo'],
  },
  {
    id: 'data-science',
    number: 17,
    title: 'Data Science Laboratory & CSV Explorer',
    shortTitle: 'Data Science Lab',
    path: '/data-science',
    group: 'PND Capstone & Data',
    summary: 'Upload custom CSV files, inspect missing values & outliers, apply normalization/standardization, engineer features & split datasets.',
    keywords: ['data science', 'csv', 'upload', 'cleaning', 'missing values', 'outliers', 'scaling', 'standardization'],
  },
  {
    id: 'evaluation',
    number: 18,
    title: 'Model Evaluation & Comparison Centre',
    shortTitle: 'Model Evaluation',
    path: '/evaluation',
    group: 'PND Capstone & Data',
    summary: 'Confusion Matrix, Accuracy, Precision, Recall, F1-Score, ROC Curve, AUC, k-Fold CV, and side-by-side synthetic model benchmarks.',
    keywords: ['evaluation', 'confusion matrix', 'accuracy', 'precision', 'recall', 'f1', 'roc', 'auc', 'comparison'],
  },
  {
    id: 'what-if',
    number: 19,
    title: 'What-If Sensitivity Playground',
    shortTitle: 'What-If Lab',
    path: '/what-if',
    group: 'Visual & 3D Studios',
    summary: 'Interactive perturbation scenarios testing class imbalance, learning rate instability, tree depth variance, and FMCG demand shocks.',
    keywords: ['what-if', 'sensitivity', 'stress test', 'scenarios', 'imbalance'],
  },
  {
    id: 'ai-assistant',
    number: 20,
    title: 'NEXORA AI Learning Assistant',
    shortTitle: 'NEXORA AI',
    path: '/ai-assistant',
    group: 'AI & Academic',
    summary: 'Conversational ML & Mathematics tutor with curated prompts, server-side Gemini proxy, and clearly labelled offline fallback mode.',
    keywords: ['ai', 'assistant', 'tutor', 'chat', 'nexora ai', 'gemini', 'help'],
  },
  {
    id: 'artifacts',
    number: 21,
    title: 'Digital Artifact Gallery',
    shortTitle: 'Artifact Gallery',
    path: '/artifacts',
    group: 'AI & Academic',
    summary: 'Curated showcase of NEXORA mathematical diagrams, interactive workflows, 3D scientific models, and reproducible Python scripts.',
    keywords: ['artifacts', 'gallery', 'diagrams', 'workflows', 'showcase'],
  },
  {
    id: 'academic',
    number: 22,
    title: 'Academic Profile, Glossary & Documentation',
    shortTitle: 'Academic & Docs',
    path: '/academic',
    group: 'AI & Academic',
    summary: 'Kaifa Shareef (BSM-23-26) academic profile, searchable ML/Math glossary, formula reference cards, and downloadable documentation.',
    keywords: ['academic', 'kaifa shareef', 'bsm-23-26', 'glossary', 'documentation', 'formulas', 'bzu', 'caspam'],
  },
];

export interface PndSkuRecord {
  sku_id: string;
  product_name: string;
  category: string;
  avg_daily_demand: number;
  demand_std: number;
  current_stock: number;
  in_transit_stock: number;
  lead_time_days: number;
  supplier_reliability: number;
  promotion_active: number; // 0 or 1
  seasonal_index: number;
  recent_sales_trend: number;
  stockout_risk_label: number; // 0 = Low/Safe, 1 = Elevated/High Risk (synthetic demo label)
}

/**
 * Exact 18 synthetic demonstration SKUs matching /data/synthetic-demo-data.csv.
 * DATA INTEGRITY NOTICE: Synthetic educational records only — not real PND ERP data.
 */
export const PND_SYNTHETIC_SKUS: PndSkuRecord[] = [
  { sku_id: 'DEMO-SKU-001', product_name: 'UHT Milk Pack 1L (Carton)', category: 'Dairy & Beverages', avg_daily_demand: 145, demand_std: 34, current_stock: 260, in_transit_stock: 0, lead_time_days: 5, supplier_reliability: 0.72, promotion_active: 1, seasonal_index: 1.28, recent_sales_trend: 0.24, stockout_risk_label: 1 },
  { sku_id: 'DEMO-SKU-002', product_name: 'Black Tea Leaf 450g', category: 'Hot Beverages', avg_daily_demand: 112, demand_std: 18, current_stock: 980, in_transit_stock: 200, lead_time_days: 4, supplier_reliability: 0.94, promotion_active: 0, seasonal_index: 1.05, recent_sales_trend: 0.04, stockout_risk_label: 0 },
  { sku_id: 'DEMO-SKU-003', product_name: 'Cooking Oil Pouch 1L', category: 'Edible Oils', avg_daily_demand: 168, demand_std: 42, current_stock: 390, in_transit_stock: 100, lead_time_days: 6, supplier_reliability: 0.68, promotion_active: 1, seasonal_index: 1.32, recent_sales_trend: 0.29, stockout_risk_label: 1 },
  { sku_id: 'DEMO-SKU-004', product_name: 'Laundry Detergent 1kg', category: 'Home Care', avg_daily_demand: 94, demand_std: 19, current_stock: 510, in_transit_stock: 0, lead_time_days: 5, supplier_reliability: 0.85, promotion_active: 0, seasonal_index: 1.08, recent_sales_trend: 0.09, stockout_risk_label: 0 },
  { sku_id: 'DEMO-SKU-005', product_name: 'Instant Noodles Family Pack', category: 'Packaged Foods', avg_daily_demand: 130, demand_std: 31, current_stock: 310, in_transit_stock: 50, lead_time_days: 5, supplier_reliability: 0.74, promotion_active: 1, seasonal_index: 1.22, recent_sales_trend: 0.19, stockout_risk_label: 1 },
  { sku_id: 'DEMO-SKU-006', product_name: 'Mineral Water 1.5L (Case)', category: 'Beverages', avg_daily_demand: 190, demand_std: 49, current_stock: 420, in_transit_stock: 0, lead_time_days: 4, supplier_reliability: 0.79, promotion_active: 1, seasonal_index: 1.38, recent_sales_trend: 0.31, stockout_risk_label: 1 },
  { sku_id: 'DEMO-SKU-007', product_name: 'Biscuit Cream Twin Pack', category: 'Confectionery', avg_daily_demand: 88, demand_std: 14, current_stock: 860, in_transit_stock: 150, lead_time_days: 4, supplier_reliability: 0.95, promotion_active: 0, seasonal_index: 0.96, recent_sales_trend: -0.02, stockout_risk_label: 0 },
  { sku_id: 'DEMO-SKU-008', product_name: 'Bath Soap Herbal 115g', category: 'Personal Care', avg_daily_demand: 76, demand_std: 15, current_stock: 440, in_transit_stock: 0, lead_time_days: 6, supplier_reliability: 0.82, promotion_active: 0, seasonal_index: 1.12, recent_sales_trend: 0.08, stockout_risk_label: 0 },
  { sku_id: 'DEMO-SKU-009', product_name: 'Dishwash Liquid Lemon 500ml', category: 'Home Care', avg_daily_demand: 64, demand_std: 12, current_stock: 590, in_transit_stock: 100, lead_time_days: 5, supplier_reliability: 0.91, promotion_active: 0, seasonal_index: 0.98, recent_sales_trend: 0.01, stockout_risk_label: 0 },
  { sku_id: 'DEMO-SKU-010', product_name: 'Mango Nectar Juice 250ml', category: 'Beverages', avg_daily_demand: 154, demand_std: 44, current_stock: 310, in_transit_stock: 80, lead_time_days: 5, supplier_reliability: 0.71, promotion_active: 1, seasonal_index: 1.35, recent_sales_trend: 0.27, stockout_risk_label: 1 },
  { sku_id: 'DEMO-SKU-011', product_name: 'Toothpaste Mint 140g', category: 'Personal Care', avg_daily_demand: 58, demand_std: 9, current_stock: 680, in_transit_stock: 0, lead_time_days: 5, supplier_reliability: 0.96, promotion_active: 0, seasonal_index: 0.95, recent_sales_trend: -0.03, stockout_risk_label: 0 },
  { sku_id: 'DEMO-SKU-012', product_name: 'Spices Mix Recipe Box 50g', category: 'Condiments', avg_daily_demand: 105, demand_std: 28, current_stock: 340, in_transit_stock: 0, lead_time_days: 6, supplier_reliability: 0.76, promotion_active: 1, seasonal_index: 1.24, recent_sales_trend: 0.16, stockout_risk_label: 1 },
  { sku_id: 'DEMO-SKU-013', product_name: 'Infant Cereal 350g Tin', category: 'Nutrition', avg_daily_demand: 48, demand_std: 11, current_stock: 210, in_transit_stock: 40, lead_time_days: 7, supplier_reliability: 0.73, promotion_active: 0, seasonal_index: 1.15, recent_sales_trend: 0.12, stockout_risk_label: 1 },
  { sku_id: 'DEMO-SKU-014', product_name: 'Shampoo Anti-Dandruff 180ml', category: 'Personal Care', avg_daily_demand: 72, demand_std: 16, current_stock: 520, in_transit_stock: 120, lead_time_days: 5, supplier_reliability: 0.89, promotion_active: 0, seasonal_index: 1.02, recent_sales_trend: 0.03, stockout_risk_label: 0 },
  { sku_id: 'DEMO-SKU-015', product_name: 'Tomato Ketchup Pouch 800g', category: 'Condiments', avg_daily_demand: 82, demand_std: 21, current_stock: 380, in_transit_stock: 0, lead_time_days: 5, supplier_reliability: 0.81, promotion_active: 1, seasonal_index: 1.14, recent_sales_trend: 0.11, stockout_risk_label: 1 },
  { sku_id: 'DEMO-SKU-016', product_name: 'Powdered Milk 400g Refill', category: 'Dairy & Beverages', avg_daily_demand: 98, demand_std: 27, current_stock: 245, in_transit_stock: 60, lead_time_days: 6, supplier_reliability: 0.69, promotion_active: 1, seasonal_index: 1.26, recent_sales_trend: 0.21, stockout_risk_label: 1 },
  { sku_id: 'DEMO-SKU-017', product_name: 'Antiseptic Liquid 250ml', category: 'Health Care', avg_daily_demand: 42, demand_std: 8, current_stock: 490, in_transit_stock: 0, lead_time_days: 4, supplier_reliability: 0.93, promotion_active: 0, seasonal_index: 0.94, recent_sales_trend: -0.04, stockout_risk_label: 0 },
  { sku_id: 'DEMO-SKU-018', product_name: 'Salty Crisps Multipack', category: 'Snacks', avg_daily_demand: 122, demand_std: 33, current_stock: 460, in_transit_stock: 90, lead_time_days: 4, supplier_reliability: 0.84, promotion_active: 0, seasonal_index: 1.16, recent_sales_trend: 0.10, stockout_risk_label: 0 },
];

export const PYTHON_RF_SCRIPT = `"""
NEXORA — Interactive Machine Learning Studio (MATH 461, CASPAM, BZU Multan)
Student: Kaifa Shareef (BSM-23-26) | Instructor: Prof. Dr. Imran Javaid

Random Forest Training Workflow for PND FMCG Stockout Risk Prediction.
DATA INTEGRITY NOTICE: Runs on synthetic demonstration data (data/synthetic-demo-data.csv)
until authorized Pak National Distributors (PND) ERP records are supplied.
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    inv_pos = out["current_stock"] + out["in_transit_stock"]
    out["days_cover"] = inv_pos / out["avg_daily_demand"].clip(lower=1.0)
    out["demand_cv"] = out["demand_std"] / out["avg_daily_demand"].clip(lower=1.0)
    out["inv_pos_ratio"] = inv_pos / (out["avg_daily_demand"] * out["lead_time_days"]).clip(lower=1.0)
    return out


def main() -> None:
    df = pd.read_csv("data/synthetic-demo-data.csv")
    df = engineer_features(df)

    feature_cols = [
        "days_cover",
        "demand_cv",
        "lead_time_days",
        "supplier_reliability",
        "promotion_active",
        "seasonal_index",
        "recent_sales_trend",
        "inv_pos_ratio",
    ]
    X = df[feature_cols]
    y = df["stockout_risk_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=461
    )

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        max_features="sqrt",
        class_weight="balanced",
        oob_score=True,
        random_state=461,
    )
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]

    print("=== NEXORA PND DEMONSTRATION RANDOM FOREST EVALUATION ===")
    print(f"OOB Accuracy: {rf.oob_score_:.4f}")
    print(f"Test ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
    print("Confusion Matrix:\\n", confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred, digits=4))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=461)
    cv_f1 = cross_val_score(rf, X, y, cv=cv, scoring="f1")
    print(f"5-Fold Stratified CV F1: {cv_f1.mean():.4f} +/- {cv_f1.std():.4f}")


if __name__ == "__main__":
    main()`;

export interface FormulaCard {
  id: string;
  category: 'Linear Algebra' | 'Probability & Statistics' | 'Calculus & Optimization' | 'Supervised & Ensembles' | 'Evaluation';
  title: string;
  tex: string;
  note: string;
}

export const FORMULA_CARDS: FormulaCard[] = [
  {
    id: 'f-ols',
    category: 'Linear Algebra',
    title: 'Ordinary Least Squares Normal Equation',
    tex: String.raw`\hat{\mathbf{w}} = (\mathbf{X}^\top \mathbf{X} + \lambda \mathbf{I})^{-1}\mathbf{X}^\top \mathbf{y}`,
    note: 'Closed-form minimizer of L2-regularized squared error loss.',
  },
  {
    id: 'f-eigen',
    category: 'Linear Algebra',
    title: 'PCA Covariance Eigendecomposition',
    tex: String.raw`\Sigma \mathbf{v}_k = \lambda_k \mathbf{v}_k, \quad \Sigma = \frac{1}{n-1}\tilde{\mathbf{X}}^\top \tilde{\mathbf{X}}`,
    note: 'Principal directions maximize projected sample variance.',
  },
  {
    id: 'f-bayes',
    category: 'Probability & Statistics',
    title: "Bayes' Theorem",
    tex: String.raw`P(Y=c \mid \mathbf{x}) = \frac{P(\mathbf{x} \mid Y=c)\,P(Y=c)}{\sum_{k} P(\mathbf{x} \mid Y=k)\,P(Y=k)}`,
    note: 'Posterior belief update combining class prior and feature likelihood.',
  },
  {
    id: 'f-corr',
    category: 'Probability & Statistics',
    title: 'Pearson Correlation Coefficient',
    tex: String.raw`r_{xy} = \frac{\sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2}\sqrt{\sum (y_i - \bar{y})^2}}`,
    note: 'Scale-invariant measure of linear association in [-1, 1].',
  },
  {
    id: 'f-gd',
    category: 'Calculus & Optimization',
    title: 'Gradient Descent Update Rule',
    tex: String.raw`\theta^{(t+1)} = \theta^{(t)} - \eta \nabla_{\theta}\mathcal{L}(\theta^{(t)})`,
    note: 'Iterative first-order descent opposite the steepest ascent vector.',
  },
  {
    id: 'f-dist',
    category: 'Calculus & Optimization',
    title: 'Minkowski, Euclidean (p=2) & Manhattan (p=1)',
    tex: String.raw`d_p(\mathbf{x},\mathbf{z}) = \left(\sum_{j=1}^{d} |x_j - z_j|^p\right)^{1/p}`,
    note: 'Foundational metric geometry powering kNN and k-Means.',
  },
  {
    id: 'f-gini',
    category: 'Supervised & Ensembles',
    title: 'CART Gini Impurity & Split Gain',
    tex: String.raw`G(S) = 1 - \sum_{c=1}^{C} p_c^2, \quad \Delta G = G(S) - \frac{|S_L|}{|S|}G(S_L) - \frac{|S_R|}{|S|}G(S_R)`,
    note: 'Splitting criterion minimized recursively in Decision Trees & Random Forests.',
  },
  {
    id: 'f-rf',
    category: 'Supervised & Ensembles',
    title: 'Random Forest Ensemble Probability',
    tex: String.raw`\hat{P}_{\text{RF}}(Y=1 \mid \mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} \mathbb{I}\!\left(h_b(\mathbf{x}) = 1\right)`,
    note: 'Variance reduction through bootstrap aggregation + random feature subspaces.',
  },
  {
    id: 'f-svm',
    category: 'Supervised & Ensembles',
    title: 'Soft-Margin SVM Primal Objective',
    tex: String.raw`\min_{\mathbf{w}, b, \xi} \frac{1}{2}\|\mathbf{w}\|_2^2 + C\sum_{i=1}^{n}\xi_i \;\;\text{s.t.}\;\; y_i(\mathbf{w}^\top \phi(\mathbf{x}_i)+b) \ge 1 - \xi_i`,
    note: 'Maximizes geometric margin 2/||w|| while trading slack penalties via C.',
  },
  {
    id: 'f-f1',
    category: 'Evaluation',
    title: 'Precision, Recall, F1 & ROC-AUC',
    tex: String.raw`F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2\,\text{TP}}{2\,\text{TP} + \text{FP} + \text{FN}}`,
    note: 'Harmonic mean critical for imbalanced FMCG stockout triage.',
  },
];

export interface GlossaryItem {
  term: string;
  category: string;
  definition: string;
  formula?: string;
}

export const GLOSSARY_TERMS: GlossaryItem[] = [
  { term: 'Random Forest', category: 'Ensembles', definition: 'An ensemble of B decorrelated CART trees trained on bootstrap samples with random feature subsampling at each split to lower variance without inflating bias.', formula: String.raw`\hat{y} = \operatorname{mode}\{h_1(\mathbf{x}),\dots,h_B(\mathbf{x})\}` },
  { term: 'Out-Of-Bag (OOB) Error', category: 'Ensembles', definition: 'Internal validation error computed for each sample using only the ~36.8% of bootstrap trees that excluded that sample during training.' },
  { term: 'Gini Impurity', category: 'Trees', definition: 'Probability that a randomly drawn item from a node would be misclassified if labelled according to the node class distribution.', formula: String.raw`G = 1 - \sum_c p_c^2` },
  { term: 'Shannon Entropy', category: 'Trees', definition: 'Information-theoretic measure of node uncertainty in bits; split information gain maximizes entropy drop.', formula: String.raw`H = -\sum_c p_c \log_2 p_c` },
  { term: 'Days of Inventory Cover', category: 'PND Capstone', definition: 'Number of days current plus in-transit stock can satisfy average daily SKU demand.', formula: String.raw`\text{days\_cover} = \frac{S_{\text{cur}} + S_{\text{transit}}}{\max(1, \bar{D})}` },
  { term: 'Demand Coefficient of Variation', category: 'PND Capstone', definition: 'Normalized volatility of SKU demand; higher values indicate erratic retailer ordering and greater safety-stock need.', formula: String.raw`\text{demand\_cv} = \frac{\sigma_D}{\bar{D}}` },
  { term: 'Inventory Position Ratio', category: 'PND Capstone', definition: 'Ratio of available plus in-transit inventory to expected demand across the supplier replenishment lead time.', formula: String.raw`\text{inv\_pos\_ratio} = \frac{S_{\text{cur}} + S_{\text{transit}}}{\bar{D}\cdot L}` },
  { term: 'Bias-Variance Tradeoff', category: 'Theory', definition: 'Decomposition of expected squared generalization error into irreducible noise, squared model bias, and estimator variance.', formula: String.raw`\mathbb{E}[(y-\hat{f})^2] = \text{Bias}^2 + \text{Var} + \sigma_\varepsilon^2` },
  { term: 'Gradient Descent', category: 'Optimization', definition: 'Iterative algorithm moving parameters opposite the gradient of a differentiable loss surface with step size eta.' },
  { term: 'Support Vector Machine', category: 'Classification', definition: 'Max-margin linear or kernelized classifier determined solely by training points lying on or inside the margin (support vectors).' },
  { term: 'Kernel Trick', category: 'Classification', definition: 'Computing inner products in a high-dimensional feature space directly via a positive semi-definite kernel K(x, z).' },
  { term: 'Principal Component Analysis', category: 'Unsupervised', definition: 'Orthogonal linear projection onto leading eigenvectors of the centered covariance matrix maximizing retained variance.' },
  { term: 'K-Means Clustering', category: 'Unsupervised', definition: 'Iterative alternating minimization of within-cluster sum of squared Euclidean distances (inertia) around K centroids.' },
  { term: 'Stratified k-Fold Cross-Validation', category: 'Validation', definition: 'Partitioning data into k folds preserving class proportions in every fold to yield lower-variance generalization estimates.' },
  { term: 'ROC Curve & AUC', category: 'Validation', definition: 'Plot of True Positive Rate vs False Positive Rate across all classification thresholds; AUC measures ranking probability.' },
  { term: 'Feature Scaling (Standardization)', category: 'Preprocessing', definition: 'Transforming numeric columns to zero mean and unit variance so distance- and gradient-based models treat features equitably.', formula: String.raw`z = \frac{x - \mu}{\sigma}` },
  { term: 'Regularization (L2 / Ridge)', category: 'Theory', definition: 'Adding a squared weight norm penalty to shrink parameters and suppress collinearity-driven variance.' },
  { term: 'Bayes Theorem', category: 'Probability', definition: 'Exact rule updating prior class probability P(Y) with observed evidence likelihood P(X|Y) to form posterior P(Y|X).' },
];
