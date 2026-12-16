/**
 * PND (Pak National Distributors, Multan) FMCG Stockout Risk Feature Engineering
 * and Live Browser Random Forest Engine.
 *
 * DATA INTEGRITY NOTICE:
 * All training and inference records in this browser module are synthetic
 * educational demonstrations aligned with /data/synthetic-demo-data.csv and
 * /python/train_random_forest.py. They do NOT represent real PND ERP data.
 */

import { SeededRNG } from './rng';
import { PND_SYNTHETIC_SKUS, type PndSkuRecord } from '../data/nexoraData';
import {
  fitRandomForest,
  predictRandomForestPoint,
  type RandomForestModel,
} from '../algorithms/random-forest/engine';

export const PND_FEATURE_NAMES = [
  'Days Cover',
  'Demand CV',
  'Lead Time (d)',
  'Supplier Rel.',
  'Promotion',
  'Seasonal Index',
  'Sales Trend',
  'Inv. Pos. Ratio',
] as const;

export const PND_FEATURE_KEYS = [
  'days_cover',
  'demand_cv',
  'lead_time_days',
  'supplier_reliability',
  'promotion_active',
  'seasonal_index',
  'recent_sales_trend',
  'inv_pos_ratio',
] as const;

export interface PndEngineeredFeatures {
  inv_pos: number;
  days_cover: number;
  demand_cv: number;
  inv_pos_ratio: number;
  reorder_level: number;
  vector: number[];
}

export type RiskTier = 'Low' | 'Medium' | 'High';

export interface PndPredictionResult {
  probability: number;
  riskTier: RiskTier;
  predictedLabel: number;
  treeVotesHigh: number;
  totalTrees: number;
  engineered: PndEngineeredFeatures;
  contributions: Array<{
    feature: string;
    value: string;
    riskDirection: 'increases' | 'reduces' | 'neutral';
    impactScore: number; // 0..100 normalized visualization bar
  }>;
  recommendedAction: string;
}

/**
 * Mirrors python/train_random_forest.py `engineer_features` exactly.
 */
export function engineerPndFeatures(sku: Omit<PndSkuRecord, 'sku_id' | 'product_name' | 'category' | 'stockout_risk_label'>): PndEngineeredFeatures {
  const demandSafe = Math.max(1, sku.avg_daily_demand);
  const leadSafe = Math.max(1, sku.lead_time_days);
  const invPos = sku.current_stock + sku.in_transit_stock;
  const daysCover = invPos / demandSafe;
  const demandCv = sku.demand_std / demandSafe;
  const invPosRatio = invPos / Math.max(1, demandSafe * leadSafe);
  const safetyStock = Math.round(1.65 * sku.demand_std * Math.sqrt(leadSafe));
  const reorderLevel = Math.round(demandSafe * leadSafe + safetyStock);

  return {
    inv_pos: invPos,
    days_cover: daysCover,
    demand_cv: demandCv,
    inv_pos_ratio: invPosRatio,
    reorder_level: reorderLevel,
    vector: [
      daysCover,
      demandCv,
      sku.lead_time_days,
      sku.supplier_reliability,
      sku.promotion_active,
      sku.seasonal_index,
      sku.recent_sales_trend,
      invPosRatio,
    ],
  };
}

export function classifyRiskTier(probability: number): RiskTier {
  if (probability >= 0.65) return 'High';
  if (probability >= 0.35) return 'Medium';
  return 'Low';
}

/**
 * Generates a reproducible synthetic FMCG training cohort around the 18 canonical
 * PND synthetic SKUs so browser-side Random Forest models exhibit realistic variance,
 * smooth decision probabilities, and valid OOB accuracy estimates.
 */
export function buildSyntheticPndTrainingSet(
  baseSkus: readonly PndSkuRecord[] = PND_SYNTHETIC_SKUS,
  augmentedCount = 126,
  seed = 461
): { X: number[][]; y: number[]; rows: PndSkuRecord[] } {
  const rng = new SeededRNG(seed);
  const rows: PndSkuRecord[] = [...baseSkus];

  for (let i = 0; i < augmentedCount; i++) {
    const template = baseSkus[i % baseSkus.length];
    const demand = Math.max(20, Math.round(template.avg_daily_demand * (0.78 + rng.next() * 0.48)));
    const demandStd = Math.max(4, Math.round(demand * (0.12 + rng.next() * 0.24)));
    const currentStock = Math.max(40, Math.round(template.current_stock * (0.55 + rng.next() * 0.95)));
    const inTransit = Math.max(0, Math.round(template.in_transit_stock * (0.4 + rng.next() * 1.2)));
    const leadTime = Math.max(2, Math.min(10, Math.round(template.lead_time_days + rng.normal(0, 1.1))));
    const reliability = Math.max(0.55, Math.min(0.99, Number((template.supplier_reliability + rng.normal(0, 0.06)).toFixed(2))));
    const promo = rng.next() < (template.promotion_active ? 0.72 : 0.22) ? 1 : 0;
    const seasonal = Math.max(0.8, Math.min(1.55, Number((template.seasonal_index + rng.normal(0, 0.08)).toFixed(2))));
    const trend = Math.max(-0.18, Math.min(0.45, Number((template.recent_sales_trend + rng.normal(0, 0.07)).toFixed(2))));

    const eng = engineerPndFeatures({
      avg_daily_demand: demand,
      demand_std: demandStd,
      current_stock: currentStock,
      in_transit_stock: inTransit,
      lead_time_days: leadTime,
      supplier_reliability: reliability,
      promotion_active: promo,
      seasonal_index: seasonal,
      recent_sales_trend: trend,
    });

    // Synthetic underlying risk score (transparently mathematical for educational simulation)
    const latentRisk =
      (1.15 - eng.inv_pos_ratio) * 2.5 +
      (4.8 - eng.days_cover) * 0.42 +
      eng.demand_cv * 2.2 +
      (0.85 - reliability) * 4.0 +
      promo * 0.65 +
      (seasonal - 1.05) * 1.9 +
      trend * 2.4 +
      rng.normal(0, 0.35);

    const label = latentRisk >= 0.45 ? 1 : 0;
    rows.push({
      sku_id: `SYN-${String(i + 19).padStart(3, '0')}`,
      product_name: `${template.product_name} (Sim #${i + 1})`,
      category: template.category,
      avg_daily_demand: demand,
      demand_std: demandStd,
      current_stock: currentStock,
      in_transit_stock: inTransit,
      lead_time_days: leadTime,
      supplier_reliability: reliability,
      promotion_active: promo,
      seasonal_index: seasonal,
      recent_sales_trend: trend,
      stockout_risk_label: label,
    });
  }

  const X = rows.map((r) => engineerPndFeatures(r).vector);
  const y = rows.map((r) => r.stockout_risk_label);
  return { X, y, rows };
}

export function trainPndRandomForest(
  skus: readonly PndSkuRecord[] = PND_SYNTHETIC_SKUS,
  options: { nTrees?: number; maxDepth?: number; maxFeatures?: number; seed?: number } = {}
): { model: RandomForestModel; trainingSize: number; X: number[][]; y: number[] } {
  const { X, y } = buildSyntheticPndTrainingSet(skus, 126, options.seed ?? 461);
  const model = fitRandomForest(X, y, {
    nTrees: options.nTrees ?? 35,
    maxDepth: options.maxDepth ?? 5,
    maxFeatures: options.maxFeatures ?? 3,
    bootstrap: true,
    criterion: 'gini',
    seed: options.seed ?? 461,
  });
  return { model, trainingSize: X.length, X, y };
}

export function predictPndSku(
  model: RandomForestModel,
  sku: Omit<PndSkuRecord, 'sku_id' | 'product_name' | 'category' | 'stockout_risk_label'>
): PndPredictionResult {
  const engineered = engineerPndFeatures(sku);
  const pred = predictRandomForestPoint(model, engineered.vector);
  const probability = pred.voteFractions[1] ?? 0;
  const riskTier = classifyRiskTier(probability);
  const treeVotesHigh = Math.round(probability * model.trees.length);

  // Transparent feature-by-feature perturbation attribution relative to neutral reference
  const neutralRef = [6.0, 0.16, 4.5, 0.90, 0, 1.0, 0.02, 1.35];
  const rawContribs = engineered.vector.map((val, idx) => {
    const perturbed = [...engineered.vector];
    perturbed[idx] = neutralRef[idx];
    const pWithout = predictRandomForestPoint(model, perturbed).voteFractions[1] ?? 0;
    const delta = probability - pWithout;
    return { idx, val, delta };
  });

  const maxAbs = Math.max(0.08, ...rawContribs.map((c) => Math.abs(c.delta)));
  const contributions = rawContribs
    .map((c) => {
      const formatted =
        c.idx === 4
          ? c.val === 1
            ? 'Active'
            : 'Inactive'
          : c.idx === 3
            ? `${Math.round(c.val * 100)}%`
            : c.idx === 6
              ? `${c.val >= 0 ? '+' : ''}${Math.round(c.val * 100)}%`
              : c.val.toFixed(2);
      return {
        feature: PND_FEATURE_NAMES[c.idx],
        value: formatted,
        riskDirection: (c.delta > 0.02 ? 'increases' : c.delta < -0.02 ? 'reduces' : 'neutral') as
          | 'increases'
          | 'reduces'
          | 'neutral',
        impactScore: Math.min(100, Math.round((Math.abs(c.delta) / maxAbs) * 100)),
      };
    })
    .sort((a, b) => b.impactScore - a.impactScore);

  let recommendedAction = 'Maintain standard weekly replenishment cycle and monitor demand CV.';
  if (riskTier === 'High') {
    const gap = Math.max(0, engineered.reorder_level - engineered.inv_pos);
    recommendedAction = `Urgent replenishment advised: raise order by ~${gap > 0 ? gap : Math.round(sku.avg_daily_demand * 3)} units, expedite Multan hub dispatch, and verify backup supplier.`;
  } else if (riskTier === 'Medium') {
    recommendedAction = `Schedule proactive reorder review within 48 hours; buffer safety stock ahead of lead time (${sku.lead_time_days}d).`;
  }

  return {
    probability,
    riskTier,
    predictedLabel: pred.predictedClass,
    treeVotesHigh,
    totalTrees: model.trees.length,
    engineered,
    contributions,
    recommendedAction,
  };
}
