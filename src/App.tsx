import React, { useEffect, useState } from 'react';
import { HashRouter, Navigate, Route, Routes } from 'react-router-dom';
import { ThemeProvider } from './context/ThemeContext';
import { ErrorBoundary } from './components/ErrorBoundary';
import { NexoraLayout } from './components/NexoraLayout';
import { HomeCommandCentre } from './components/HomeCommandCentre';
import { MLIntroPage, MLParadigmsPage, MLGeneralizationPage } from './components/MLLabPages';
import { LinearAlgebraPage, ProbabilityStatsPage, CalculusMetricsPage } from './components/MathFoundationsPages';
import {
  RegressionAlgorithmsPage,
  RandomForestStudioPage,
  ClassificationClusteringPage,
} from './components/AlgorithmExplorerPages';
import { Visualization2DLab } from './components/Visualization2DLab';
import { Visualization3DLab } from './components/Visualization3DLab';
import { AlgorithmAnimationLab } from './components/AlgorithmAnimationLab';
import { PndProjectDataPage, PndDashboardPage } from './components/PndStockoutStudio';
import { InteractiveSimulator } from './components/InteractiveSimulator';
import { DataScienceLab } from './components/DataScienceLab';
import { ModelEvaluationCentre, WhatIfPlaygroundPage } from './components/ModelEvaluationCentre';
import { NexoraAgent } from './components/NexoraAgent';
import { DigitalArtifactGallery } from './components/DigitalArtifactGallery';
import { AcademicAndDocsPage } from './components/AcademicAndDocsPage';

const PROGRESS_KEY = 'nexora_completed_sections_v1';

export default function App() {
  const [completedIds, setCompletedIds] = useState<string[]>(() => {
    try {
      const raw = window.localStorage.getItem(PROGRESS_KEY);
      if (!raw) return ['home'];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === 'string') : ['home'];
    } catch {
      return ['home'];
    }
  });

  useEffect(() => {
    try {
      window.localStorage.setItem(PROGRESS_KEY, JSON.stringify(completedIds));
    } catch {
      // ignore storage quota
    }
  }, [completedIds]);

  const handleToggleComplete = (id: string) => {
    setCompletedIds((prev) => (prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]));
  };

  return (
    <ThemeProvider>
      <HashRouter>
        <ErrorBoundary>
          <NexoraLayout completedIds={completedIds} onToggleComplete={handleToggleComplete}>
            <Routes>
              {/* 1. Command Centre */}
              <Route path="/" element={<HomeCommandCentre completedIds={completedIds} />} />

              {/* 2-4. Machine Learning Laboratory */}
              <Route path="/ml-lab/intro" element={<MLIntroPage />} />
              <Route path="/ml-lab/paradigms" element={<MLParadigmsPage />} />
              <Route path="/ml-lab/generalization" element={<MLGeneralizationPage />} />

              {/* 5-7. Mathematical Foundations */}
              <Route path="/math/linear-algebra" element={<LinearAlgebraPage />} />
              <Route path="/math/probability-stats" element={<ProbabilityStatsPage />} />
              <Route path="/math/calculus-optimization" element={<CalculusMetricsPage />} />

              {/* 8-10. Advanced Algorithm Explorer */}
              <Route path="/algorithms/regression" element={<RegressionAlgorithmsPage />} />
              <Route path="/algorithms/random-forest" element={<RandomForestStudioPage />} />
              <Route path="/algorithms/classification-clustering" element={<ClassificationClusteringPage />} />

              {/* 11-13. Visual, 3D & Animation Laboratories */}
              <Route path="/viz-2d" element={<Visualization2DLab />} />
              <Route path="/viz-3d" element={<Visualization3DLab />} />
              <Route path="/animations" element={<AlgorithmAnimationLab />} />

              {/* 14-18. PND Capstone, Simulator, Data Science & Model Evaluation */}
              <Route path="/pnd-project" element={<PndProjectDataPage />} />
              <Route path="/pnd-dashboard" element={<PndDashboardPage />} />
              <Route path="/simulator" element={<InteractiveSimulator />} />
              <Route path="/data-science" element={<DataScienceLab />} />
              <Route path="/evaluation" element={<ModelEvaluationCentre />} />

              {/* 19. What-If Sensitivity Playground */}
              <Route path="/what-if" element={<WhatIfPlaygroundPage />} />

              {/* 20-22. NEXORA AI, Digital Artifacts & Academic Docs */}
              <Route path="/ai-assistant" element={<NexoraAgent />} />
              <Route path="/artifacts" element={<DigitalArtifactGallery />} />
              <Route path="/academic" element={<AcademicAndDocsPage />} />

              {/* Fallback */}
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </NexoraLayout>
        </ErrorBoundary>
      </HashRouter>
    </ThemeProvider>
  );
}
