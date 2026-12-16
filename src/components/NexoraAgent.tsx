import React, { useEffect, useRef, useState } from 'react';
import { Send, Sparkles, Wifi, WifiOff, RotateCcw } from 'lucide-react';
import { ACADEMIC_INFO } from '../data/nexoraData';

interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  mode?: 'live' | 'fallback';
}

const STARTER_PROMPTS = [
  'Why is Random Forest ideal for PND FMCG stockout risk prediction?',
  'Explain the bias-variance tradeoff mathematically.',
  'How do days_cover, demand_cv, and inv_pos_ratio help detect stockouts?',
  'How does Gradient Descent learning rate affect convergence?',
  'Explain Bayes Theorem with a supply-chain alert example.',
  'How do I run python/train_random_forest.py on my own CSV?',
];

function generateEducationalFallbackReply(question: string): string {
  const q = question.toLowerCase();

  if (q.includes('random forest') || q.includes('pnd') || q.includes('stockout') || q.includes('days_cover')) {
    return [
      'Random Forest is the primary model in NEXORA\'s PND (Pak National Distributors, Multan) FMCG Stockout Risk Prediction capstone for three mathematical reasons:',
      '',
      '1. Variance Reduction via Bagging & Subspace Splitting: Each CART tree trains on a bootstrap sample and considers m = √d random features per split, reducing ensemble variance to ρσ² + ((1 − ρ)/B)σ².',
      '2. Nonlinear Interaction Capture: Stockout risk rarely depends on one variable alone—it spikes when low days_cover = (current_stock + in_transit)/avg_daily_demand coincides with high demand_cv = demand_std/avg_daily_demand, active promotions, and lower supplier reliability.',
      '3. Built-In OOB Validation & Interpretability: Excluded ~36.8% out-of-bag samples give immediate generalization feedback while mean Gini decrease ranks operational drivers.',
      '',
      'Data Integrity Reminder: Browser dashboards run on synthetic demonstration records (data/synthetic-demo-data.csv) until authorized PND ERP data is connected.',
    ].join('\n');
  }

  if (q.includes('bias') || q.includes('variance') || q.includes('overfit')) {
    return [
      'The Bias-Variance Decomposition expresses expected squared generalization error as:',
      'E[(y − f̂(x))²] = Bias²[f̂(x)] + Var[f̂(x)] + σ_ε²',
      '',
      '• High Bias (Underfitting): Model hypothesis class is too rigid (e.g., degree-1 line on curved demand) and misses true structure.',
      '• High Variance (Overfitting): Model memorizes training noise (e.g., deep unpruned single tree or degree-8 polynomial), causing test error to spike.',
      '• Remedy: Use stratified k-fold cross-validation, L2 regularization, or Random Forest ensemble averaging. Try Section 04 (Bias-Variance & CV) to see the U-shaped test error curve live.',
    ].join('\n');
  }

  if (q.includes('gradient') || q.includes('learning rate') || q.includes('optim')) {
    return [
      'Gradient Descent updates parameters iteratively opposite the gradient of the loss surface:',
      'θ^(t+1) = θ^(t) − η ∇L(θ^(t))',
      '',
      '• If η is too small: Convergence is stable but slow, needing many epochs.',
      '• If η is too large (for quadratic L = 0.5 a w², η > 2/a): Steps overshoot the valley and diverge.',
      '• Scaling features to zero mean and unit variance improves the Hessian condition number, preventing zig-zagging across elongated contours. Explore Sections 07 and 12 (3D Gradient Descent) to inspect this live.',
    ].join('\n');
  }

  if (q.includes('bayes') || q.includes('probab')) {
    return [
      'Bayes\' Theorem updates a prior belief P(H) after observing evidence E:',
      'P(H | E) = [P(E | H) · P(H)] / [P(E | H)P(H) + P(E | ¬H)P(¬H)]',
      '',
      'Supply-Chain Example: If 20% of SKUs face baseline stockout risk P(H)=0.20, a demand-spike alert triggers with 88% sensitivity P(E|H)=0.88 and 12% false alarms P(E|¬H)=0.12, then observing an alert raises posterior risk to:',
      'P(H | E) = (0.88 × 0.20) / (0.88 × 0.20 + 0.12 × 0.80) ≈ 64.7%.',
      'Experiment with these exact sliders in Section 06 (Probability & Statistics).',
    ].join('\n');
  }

  if (q.includes('python') || q.includes('scikit') || q.includes('csv')) {
    return [
      'To run the authentic scikit-learn Random Forest pipeline included in this repository:',
      '',
      '1. Install dependencies: pip install -r python/requirements.txt',
      '2. Inspect or replace data/synthetic-demo-data.csv with authorized ERP records using the same column schema.',
      '3. Execute: python python/train_random_forest.py',
      '',
      'The script engineers days_cover, demand_cv, and inv_pos_ratio, trains RandomForestClassifier(n_estimators=200, max_depth=6, max_features="sqrt", class_weight="balanced", oob_score=True, random_state=461), and prints OOB accuracy, ROC-AUC, confusion matrix, and 5-fold Stratified CV F1.',
    ].join('\n');
  }

  if (q.includes('pca') || q.includes('eigen') || q.includes('matrix') || q.includes('linear algebra')) {
    return [
      'Principal Component Analysis (PCA) projects centered data X̃ onto orthogonal eigenvectors of the sample covariance matrix Σ = (1/(n−1)) X̃ᵀX̃ satisfying Σv_k = λ_k v_k.',
      '',
      'The eigenvalue λ_k equals the exact variance captured along direction v_k, so the explained variance ratio is λ_k / Σ_j λ_j. Always standardize features beforehand when columns have different units (e.g., units in stock vs lead-time days). See Sections 05, 10, and 12 (3D PCA Projection).',
    ].join('\n');
  }

  return [
    `NEXORA Educational Assistant (Offline Fallback) — Course: ${ACADEMIC_INFO.courseCode} (${ACADEMIC_INFO.university}).`,
    '',
    'I can help you walk through:',
    '• Random Forest & Decision Trees (Gini/Entropy, bagging, OOB error, feature importance)',
    '• PND FMCG Stockout Risk Prediction (feature engineering, risk tiers, Python workflow)',
    '• Mathematical Foundations (Linear Algebra, Bayes Theorem, Gradients, Distance Metrics)',
    '• Model Evaluation (Confusion Matrix, Precision/Recall/F1, ROC-AUC, k-Fold CV)',
    '',
    'Try asking a specific question such as "Explain the bias-variance tradeoff mathematically" or "How do days_cover and inv_pos_ratio work in PND?".',
  ].join('\n');
}

export const NexoraAgent: React.FC = () => {
  const [messages, setMessages] = useState<Message[]>([
    {
      id: 'welcome',
      role: 'assistant',
      content: `Welcome to NEXORA AI — the academic learning assistant for ${ACADEMIC_INFO.courseCode} (${ACADEMIC_INFO.departmentShort}, ${ACADEMIC_INFO.university}). Ask me about Machine Learning algorithms, mathematical foundations, Python workflows, or the PND FMCG Stockout Risk Prediction project.`,
    },
  ]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [backendStatus, setBackendStatus] = useState<'checking' | 'live' | 'fallback'>('checking');
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let active = true;
    fetch('/api/health')
      .then((r) => (r.ok ? r.json() : null))
      .then((data: { aiConfigured?: boolean } | null) => {
        if (!active) return;
        setBackendStatus(data?.aiConfigured ? 'live' : 'fallback');
      })
      .catch(() => {
        if (active) setBackendStatus('fallback');
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, loading]);

  const sendMessage = async (text: string) => {
    const trimmed = text.trim();
    if (!trimmed || loading) return;

    const userMsg: Message = { id: `u-${Date.now()}`, role: 'user', content: trimmed };
    setMessages((prev) => [...prev, userMsg]);
    setInput('');
    setLoading(true);

    try {
      const res = await fetch('/api/nexora-chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: trimmed,
          history: messages.slice(-6).map((m) => ({ role: m.role, content: m.content })),
        }),
      });

      if (res.ok) {
        const payload = (await res.json()) as { reply?: string };
        if (payload.reply) {
          setBackendStatus('live');
          setMessages((prev) => [
            ...prev,
            { id: `a-${Date.now()}`, role: 'assistant', content: payload.reply!, mode: 'live' },
          ]);
          setLoading(false);
          return;
        }
      }
      // Graceful, explicitly labelled fallback when server proxy or GEMINI_API_KEY is absent
      setBackendStatus('fallback');
      const fallbackText = generateEducationalFallbackReply(trimmed);
      setMessages((prev) => [
        ...prev,
        { id: `a-${Date.now()}`, role: 'assistant', content: fallbackText, mode: 'fallback' },
      ]);
    } catch {
      setBackendStatus('fallback');
      const fallbackText = generateEducationalFallbackReply(trimmed);
      setMessages((prev) => [
        ...prev,
        { id: `a-${Date.now()}`, role: 'assistant', content: fallbackText, mode: 'fallback' },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <header className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-3">
        <div className="space-y-1.5">
          <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">Section 20 · Conversational ML Tutor</div>
          <h1 className="text-2xl sm:text-3xl font-bold text-slate-100">NEXORA AI — Machine Learning Learning Assistant</h1>
          <p className="text-sm text-slate-300 max-w-3xl">
            Ask conceptual, mathematical, Python, or PND capstone questions. Uses a secure server-side Gemini proxy when configured and falls back transparently to an offline educational tutor on static hosting.
          </p>
        </div>

        <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg border text-xs font-mono shrink-0 bg-[#0B1326] border-slate-700">
          {backendStatus === 'live' ? (
            <>
              <Wifi className="w-3.5 h-3.5 text-emerald-400" />
              <span className="text-emerald-300">Live Gemini Server Proxy</span>
            </>
          ) : (
            <>
              <WifiOff className="w-3.5 h-3.5 text-amber-300" />
              <span className="text-amber-200">Offline Educational Fallback Mode</span>
            </>
          )}
        </div>
      </header>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-8 nx-panel flex flex-col h-[540px] overflow-hidden">
          <div className="px-4 py-3 border-b border-slate-800 bg-[#080F20] flex items-center justify-between">
            <div className="flex items-center gap-2 text-xs font-semibold text-cyan-300">
              <Sparkles className="w-4 h-4" /> NEXORA AI Session
            </div>
            <button
              type="button"
              onClick={() => setMessages(messages.slice(0, 1))}
              className="inline-flex items-center gap-1 text-xs text-slate-400 hover:text-slate-200"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Clear Chat
            </button>
          </div>

          <div className="flex-1 overflow-y-auto p-4 space-y-3">
            {messages.map((m) => (
              <div
                key={m.id}
                className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}
              >
                <div
                  className={`max-w-[85%] rounded-xl px-4 py-3 text-xs sm:text-sm leading-relaxed whitespace-pre-wrap ${
                    m.role === 'user'
                      ? 'bg-cyan-500/20 border border-cyan-400/50 text-cyan-50'
                      : 'bg-[#081022] border border-slate-800 text-slate-200'
                  }`}
                >
                  {m.content}
                  {m.mode === 'fallback' && (
                    <div className="mt-2 pt-2 border-t border-slate-800 text-[10px] font-mono text-amber-300">
                      Answered via Offline Educational Fallback (set server-side GEMINI_API_KEY for live Gemini replies).
                    </div>
                  )}
                </div>
              </div>
            ))}
            {loading && (
              <div className="flex justify-start">
                <div className="rounded-xl px-4 py-2.5 text-xs font-mono text-cyan-300 bg-[#081022] border border-slate-800">
                  Synthesizing mathematical explanation...
                </div>
              </div>
            )}
            <div ref={endRef} />
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              void sendMessage(input);
            }}
            className="p-3 border-t border-slate-800 bg-[#080F20] flex gap-2"
          >
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask about Random Forest, Bayes theorem, PCA, Gradient Descent, or PND..."
              aria-label="Ask NEXORA AI a question"
              className="flex-1 rounded-lg bg-[#060B17] border border-slate-700 px-3.5 py-2 text-xs sm:text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-cyan-400"
            />
            <button
              type="submit"
              disabled={loading || !input.trim()}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-cyan-500 text-slate-950 text-xs font-bold hover:bg-cyan-400 disabled:opacity-50"
            >
              <Send className="w-3.5 h-3.5" /> Send
            </button>
          </form>
        </div>

        <aside className="lg:col-span-4 space-y-4">
          <div className="nx-panel p-5 space-y-3">
            <h2 className="text-sm font-semibold text-slate-100">Example Academic Questions</h2>
            <div className="space-y-2">
              {STARTER_PROMPTS.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  onClick={() => void sendMessage(prompt)}
                  className="w-full text-left px-3 py-2 rounded-lg bg-[#060B17] border border-slate-800 hover:border-cyan-500/60 text-xs text-slate-300 hover:text-cyan-200 transition-colors"
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>

          <div className="nx-panel p-5 space-y-2 text-xs text-slate-400 leading-relaxed">
            <h3 className="text-sm font-semibold text-slate-200">Privacy &amp; Security Architecture</h3>
            <p>
              No API key is ever embedded in client-side code or requested from visitors. Live LLM calls route strictly through Express <code className="text-cyan-300">/api/nexora-chat</code> when <code className="text-cyan-300">GEMINI_API_KEY</code> is present in the server environment.
            </p>
          </div>
        </aside>
      </div>
    </div>
  );
};
