/**
 * From-scratch Gaussian Naive Bayes and Multinomial Text Naive Bayes engines.
 * Uses numerically stable log-probabilities (log-sum-exp) and Laplace / variance smoothing.
 * NEXORA — Interactive Machine Learning Studio | Kaifa Shareef (BSM-23-26) | MATH 461
 */

export interface GaussianNBModel {
  classes: number[];
  priors: number[];
  means: number[][];
  variances: number[][];
  varSmoothing: number;
}

export function fitGaussianNB(
  X: readonly (readonly number[])[],
  y: readonly number[],
  varSmoothing = 1e-6,
  priorOverride?: number[]
): GaussianNBModel {
  const classes = Array.from(new Set(y)).sort((a, b) => a - b);
  const n = X.length;
  const d = X[0]?.length ?? 1;

  const means: number[][] = [];
  const variances: number[][] = [];
  const empiricalPriors: number[] = [];

  for (const cls of classes) {
    const rows = X.filter((_, i) => y[i] === cls);
    const count = Math.max(1, rows.length);
    empiricalPriors.push(rows.length / Math.max(1, n));

    const m = Array<number>(d).fill(0);
    for (const r of rows) {
      for (let j = 0; j < d; j++) m[j] += r[j];
    }
    for (let j = 0; j < d; j++) m[j] /= count;

    const v = Array<number>(d).fill(0);
    for (const r of rows) {
      for (let j = 0; j < d; j++) {
        const diff = r[j] - m[j];
        v[j] += diff * diff;
      }
    }
    for (let j = 0; j < d; j++) v[j] = v[j] / count + varSmoothing;

    means.push(m);
    variances.push(v);
  }

  let priors = empiricalPriors;
  if (priorOverride && priorOverride.length === classes.length) {
    const sum = priorOverride.reduce((a, b) => a + b, 0);
    if (sum > 0) priors = priorOverride.map((p) => Math.max(1e-6, p / sum));
  }

  return { classes, priors, means, variances, varSmoothing };
}

export function gaussianPDF(x: number, mean: number, variance: number): number {
  return (1 / Math.sqrt(2 * Math.PI * variance)) * Math.exp(-((x - mean) ** 2) / (2 * variance));
}

export function predictGaussianNBProba(
  model: GaussianNBModel,
  x: readonly number[]
): { predictedClass: number; posteriors: number[]; logJoints: number[] } {
  const logJoints = model.classes.map((_, cIdx) => {
    let lp = Math.log(Math.max(1e-12, model.priors[cIdx]));
    for (let j = 0; j < x.length; j++) {
      const mean = model.means[cIdx][j];
      const v = model.variances[cIdx][j];
      lp += -0.5 * Math.log(2 * Math.PI * v) - ((x[j] - mean) ** 2) / (2 * v);
    }
    return lp;
  });

  const maxLog = Math.max(...logJoints);
  const exps = logJoints.map((l) => Math.exp(l - maxLog));
  const sumExp = exps.reduce((a, b) => a + b, 0);
  const posteriors = exps.map((e) => e / sumExp);

  let bestIdx = 0;
  for (let i = 1; i < posteriors.length; i++) {
    if (posteriors[i] > posteriors[bestIdx]) bestIdx = i;
  }

  return {
    predictedClass: model.classes[bestIdx],
    posteriors,
    logJoints,
  };
}

export function predictGaussianNBBatch(
  model: GaussianNBModel,
  X: readonly (readonly number[])[]
): number[] {
  return X.map((x) => predictGaussianNBProba(model, x).predictedClass);
}

/* ---------------- Multinomial Text Naive Bayes ---------------- */

export interface TextDocument {
  text: string;
  label: 0 | 1; // 0 = Ham / Academic, 1 = Spam / Promo
}

export interface MultinomialNBModel {
  alpha: number;
  vocab: string[];
  classCounts: [number, number];
  totalTokensPerClass: [number, number];
  wordCounts: Record<string, [number, number]>;
  priors: [number, number];
}

export function tokenizeText(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter((w) => w.length >= 2);
}

export function fitMultinomialNB(docs: readonly TextDocument[], alpha = 1.0): MultinomialNBModel {
  const classCounts: [number, number] = [0, 0];
  const totalTokensPerClass: [number, number] = [0, 0];
  const wordCounts: Record<string, [number, number]> = {};

  for (const doc of docs) {
    classCounts[doc.label]++;
    const tokens = tokenizeText(doc.text);
    for (const tok of tokens) {
      if (!wordCounts[tok]) wordCounts[tok] = [0, 0];
      wordCounts[tok][doc.label]++;
      totalTokensPerClass[doc.label]++;
    }
  }

  const vocab = Object.keys(wordCounts).sort();
  const totalDocs = Math.max(1, classCounts[0] + classCounts[1]);
  return {
    alpha,
    vocab,
    classCounts,
    totalTokensPerClass,
    wordCounts,
    priors: [classCounts[0] / totalDocs, classCounts[1] / totalDocs],
  };
}

export interface TextNBExplanation {
  predictedLabel: 0 | 1;
  probHam: number;
  probSpam: number;
  logJointHam: number;
  logJointSpam: number;
  tokenBreakdown: Array<{
    token: string;
    pGivenHam: number;
    pGivenSpam: number;
    logOddsRatio: number;
  }>;
}

export function predictMultinomialNB(
  model: MultinomialNBModel,
  text: string
): TextNBExplanation {
  const tokens = tokenizeText(text);
  const V = Math.max(1, model.vocab.length);
  const a = Math.max(0, model.alpha);

  let logHam = Math.log(Math.max(1e-12, model.priors[0]));
  let logSpam = Math.log(Math.max(1e-12, model.priors[1]));

  const tokenBreakdown: TextNBExplanation['tokenBreakdown'] = [];

  for (const tok of tokens) {
    const counts = model.wordCounts[tok] ?? [0, 0];
    const pHam = (counts[0] + a) / (model.totalTokensPerClass[0] + a * V);
    const pSpam = (counts[1] + a) / (model.totalTokensPerClass[1] + a * V);

    logHam += Math.log(Math.max(1e-15, pHam));
    logSpam += Math.log(Math.max(1e-15, pSpam));

    tokenBreakdown.push({
      token: tok,
      pGivenHam: pHam,
      pGivenSpam: pSpam,
      logOddsRatio: Math.log(Math.max(1e-15, pSpam) / Math.max(1e-15, pHam)),
    });
  }

  const maxLog = Math.max(logHam, logSpam);
  const e0 = Math.exp(logHam - maxLog);
  const e1 = Math.exp(logSpam - maxLog);
  const probHam = e0 / (e0 + e1);
  const probSpam = e1 / (e0 + e1);

  return {
    predictedLabel: probSpam >= probHam ? 1 : 0,
    probHam,
    probSpam,
    logJointHam: logHam,
    logJointSpam: logSpam,
    tokenBreakdown,
  };
}
