/**
 * Seeded pseudorandom number generator utilities (Mulberry32 + Box-Muller).
 * Ensures every simulation, dataset split, and algorithm initialization is 100% reproducible.
 * NEXORA — Interactive Machine Learning Studio | Kaifa Shareef (BSM-23-26) | MATH 461
 */

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class SeededRNG {
  private readonly rand: () => number;
  private spareNormal: number | null = null;

  constructor(seed: number) {
    this.rand = mulberry32(seed);
  }

  /** Uniform float in [0, 1). */
  next(): number {
    return this.rand();
  }

  /** Uniform float in [min, max). */
  uniform(min = 0, max = 1): number {
    return min + (max - min) * this.next();
  }

  /** Integer in [min, maxExclusive). */
  randint(min: number, maxExclusive: number): number {
    return min + Math.floor(this.next() * (maxExclusive - min));
  }

  /** Standard or scaled Gaussian sample via Box-Muller transform. */
  normal(mean = 0, std = 1): number {
    if (this.spareNormal !== null) {
      const val = this.spareNormal;
      this.spareNormal = null;
      return mean + std * val;
    }
    let u = 0;
    let v = 0;
    while (u <= 1e-12) u = this.next();
    while (v <= 1e-12) v = this.next();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    const z0 = mag * Math.cos(2.0 * Math.PI * v);
    const z1 = mag * Math.sin(2.0 * Math.PI * v);
    this.spareNormal = z1;
    return mean + std * z0;
  }

  /** Fisher-Yates shuffle returning a new array. */
  shuffle<T>(items: readonly T[]): T[] {
    const out = [...items];
    for (let i = out.length - 1; i > 0; i--) {
      const j = this.randint(0, i + 1);
      [out[i], out[j]] = [out[j], out[i]];
    }
    return out;
  }

  /** Sample k unique indices from [0, n). */
  sampleIndices(n: number, k: number): number[] {
    const indices = Array.from({ length: n }, (_, i) => i);
    const shuffled = this.shuffle(indices);
    return shuffled.slice(0, Math.min(k, n));
  }

  /** Sample n indices with replacement (bootstrap). */
  bootstrapIndices(n: number): number[] {
    const out: number[] = [];
    for (let i = 0; i < n; i++) {
      out.push(this.randint(0, n));
    }
    return out;
  }
}

export interface SplitIndices {
  trainIdx: number[];
  testIdx: number[];
}

/** Deterministic train/test split. */
export function trainTestSplit(n: number, testRatio = 0.25, seed = 42): SplitIndices {
  const rng = new SeededRNG(seed);
  const perm = rng.shuffle(Array.from({ length: n }, (_, i) => i));
  const testCount = Math.max(1, Math.min(n - 1, Math.round(n * testRatio)));
  return {
    testIdx: perm.slice(0, testCount),
    trainIdx: perm.slice(testCount),
  };
}

/** Deterministic k-fold cross-validation index generator. */
export function kFoldSplit(n: number, k = 5, seed = 42): SplitIndices[] {
  const rng = new SeededRNG(seed);
  const perm = rng.shuffle(Array.from({ length: n }, (_, i) => i));
  const folds: SplitIndices[] = [];
  for (let f = 0; f < k; f++) {
    const start = Math.floor((f * n) / k);
    const end = Math.floor(((f + 1) * n) / k);
    const testIdx = perm.slice(start, end);
    const trainIdx = [...perm.slice(0, start), ...perm.slice(end)];
    folds.push({ trainIdx, testIdx });
  }
  return folds;
}
