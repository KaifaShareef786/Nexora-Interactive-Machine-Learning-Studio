/**
 * Theme-aware Plotly.js styling and color-blind-safe scientific palette for NEXORA.
 * Student: Kaifa Shareef (BSM-23-26) | MATH 461 | CASPAM, BZU Multan
 */

import type { PlotlyLayout } from 'plotly.js-dist-min';

export type ResolvedTheme = 'dark' | 'high-contrast';

/** High-legibility cyan/blue/violet/emerald/amber palette tailored for midnight navy. */
export const CB_PALETTE = [
  '#22D3EE', // Electric Cyan
  '#8B5CF6', // Scientific Violet
  '#10B981', // Emerald
  '#F59E0B', // Amber
  '#3B82F6', // Royal Blue
  '#F43F5E', // Rose
];

export const HC_PALETTE = [
  '#00E5FF',
  '#FFD400',
  '#00FF88',
  '#FF6EC7',
  '#FF7A00',
  '#B388FF',
];

export const CB_SYMBOLS = [
  'circle',
  'diamond',
  'square',
  'triangle-up',
  'cross',
  'x',
];

export function getPalette(theme: ResolvedTheme): string[] {
  return theme === 'high-contrast' ? HC_PALETTE : CB_PALETTE;
}

export function getThemeTokens(theme: ResolvedTheme) {
  if (theme === 'high-contrast') {
    return {
      paperBg: '#0a0a0a',
      plotBg: '#000000',
      text: '#ffffff',
      muted: '#e4e4e7',
      grid: '#3f3f46',
      zeroLine: '#00e5ff',
      accent: '#00e5ff',
    };
  }
  return {
    paperBg: '#0B1326',
    plotBg: '#060B17',
    text: '#F1F5F9',
    muted: '#94A3B8',
    grid: '#1E293B',
    zeroLine: '#475569',
    accent: '#22D3EE',
  };
}

export function buildThemedLayout(
  theme: ResolvedTheme,
  overrides: PlotlyLayout = {}
): PlotlyLayout {
  const t = getThemeTokens(theme);

  const baseAxis = {
    gridcolor: t.grid,
    zerolinecolor: t.zeroLine,
    linecolor: t.grid,
    tickfont: { color: t.muted, family: 'JetBrains Mono, monospace', size: 11 },
    titlefont: { color: t.text, family: 'DM Sans, sans-serif', size: 12 },
  };

  const baseSceneAxis = {
    backgroundcolor: t.plotBg,
    gridcolor: t.grid,
    zerolinecolor: t.zeroLine,
    showbackground: true,
    tickfont: { color: t.muted, size: 10 },
    titlefont: { color: t.text, size: 11 },
  };

  const merged: PlotlyLayout = {
    autosize: true,
    paper_bgcolor: t.paperBg,
    plot_bgcolor: t.plotBg,
    font: {
      family: 'DM Sans, system-ui, sans-serif',
      color: t.text,
      size: 12,
    },
    margin: { l: 54, r: 22, t: 44, b: 50 },
    legend: {
      bgcolor: 'rgba(0,0,0,0)',
      font: { color: t.text, size: 11 },
      orientation: 'h',
      y: -0.22,
      x: 0,
    },
    ...overrides,
    xaxis: overrides.xaxis ? { ...baseAxis, ...overrides.xaxis } : baseAxis,
    yaxis: overrides.yaxis ? { ...baseAxis, ...overrides.yaxis } : baseAxis,
  };

  if (overrides.scene) {
    const sc = overrides.scene as Record<string, Record<string, unknown>>;
    merged.scene = {
      bgcolor: t.plotBg,
      ...overrides.scene,
      xaxis: { ...baseSceneAxis, ...(sc.xaxis ?? {}) },
      yaxis: { ...baseSceneAxis, ...(sc.yaxis ?? {}) },
      zaxis: { ...baseSceneAxis, ...(sc.zaxis ?? {}) },
    };
  }

  return merged;
}
