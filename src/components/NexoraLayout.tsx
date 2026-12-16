import React, { useEffect, useMemo, useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import {
  Menu,
  X,
  Search,
  ChevronLeft,
  ChevronRight,
  ArrowUp,
  CheckCircle2,
  Circle,
  Contrast,
} from 'lucide-react';
import { ACADEMIC_INFO, GLOSSARY_TERMS, STUDIO_SECTIONS, type StudioGroup } from '../data/nexoraData';
import { useTheme } from '../context/ThemeContext';

interface NexoraLayoutProps {
  children: React.ReactNode;
  completedIds: string[];
  onToggleComplete: (id: string) => void;
}

const GROUP_ORDER: StudioGroup[] = [
  'Command Centre',
  'ML & Math Labs',
  'Algorithm Explorer',
  'Visual & 3D Studios',
  'PND Capstone & Data',
  'AI & Academic',
];

const NexoraLogoMark: React.FC = () => (
  <svg
    width="28"
    height="28"
    viewBox="0 0 36 36"
    fill="none"
    xmlns="http://www.w3.org/2000/svg"
    aria-hidden="true"
    className="shrink-0"
  >
    <polygon
      points="18,2 32,10 32,26 18,34 4,26 4,10"
      stroke="url(#nxGrad)"
      strokeWidth="2.2"
      fill="#081226"
    />
    <path d="M12 24V12L24 24V12" stroke="#22D3EE" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
    <circle cx="18" cy="18" r="2.2" fill="#8B5CF6" />
    <defs>
      <linearGradient id="nxGrad" x1="4" y1="2" x2="32" y2="34" gradientUnits="userSpaceOnUse">
        <stop stopColor="#22D3EE" />
        <stop offset="0.55" stopColor="#3B82F6" />
        <stop offset="1" stopColor="#8B5CF6" />
      </linearGradient>
    </defs>
  </svg>
);

export const NexoraLayout: React.FC<NexoraLayoutProps> = ({
  children,
  completedIds,
  onToggleComplete,
}) => {
  const location = useLocation();
  const navigate = useNavigate();
  const { highContrast, toggleHighContrast } = useTheme();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [showBackToTop, setShowBackToTop] = useState(false);

  const currentIdx = Math.max(
    0,
    STUDIO_SECTIONS.findIndex((s) => s.path === location.pathname)
  );
  const currentSection = STUDIO_SECTIONS[currentIdx] ?? STUDIO_SECTIONS[0];
  const prevSection = currentIdx > 0 ? STUDIO_SECTIONS[currentIdx - 1] : null;
  const nextSection = currentIdx < STUDIO_SECTIONS.length - 1 ? STUDIO_SECTIONS[currentIdx + 1] : null;
  const isCurrentDone = completedIds.includes(currentSection.id);

  // Scroll to top on route change & close mobile drawer
  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'auto' });
    setMobileOpen(false);
  }, [location.pathname]);

  // Back-to-top visibility + Ctrl+K global search shortcut
  useEffect(() => {
    const onScroll = () => setShowBackToTop(window.scrollY > 360);
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setSearchOpen((prev) => !prev);
      } else if (e.key === 'Escape') {
        setSearchOpen(false);
        setMobileOpen(false);
      }
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, []);

  const searchResults = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return { sections: STUDIO_SECTIONS.slice(0, 8), terms: [] as typeof GLOSSARY_TERMS };
    const sections = STUDIO_SECTIONS.filter(
      (s) =>
        s.title.toLowerCase().includes(q) ||
        s.summary.toLowerCase().includes(q) ||
        s.keywords.some((k) => k.includes(q)) ||
        String(s.number) === q
    );
    const terms = GLOSSARY_TERMS.filter(
      (t) => t.term.toLowerCase().includes(q) || t.definition.toLowerCase().includes(q)
    ).slice(0, 4);
    return { sections, terms };
  }, [searchQuery]);

  const completionPct = Math.round((completedIds.length / STUDIO_SECTIONS.length) * 100);

  const renderSidebarNav = () => (
    <nav aria-label="NEXORA 22 Studio Sections" className="space-y-4 pb-8">
      {GROUP_ORDER.map((group) => {
        const items = STUDIO_SECTIONS.filter((s) => s.group === group);
        return (
          <div key={group} className="space-y-1">
            <div className="px-3 text-[10px] font-mono uppercase tracking-wider text-slate-500">
              {group}
            </div>
            {items.map((sec) => {
              const active = sec.path === location.pathname;
              const done = completedIds.includes(sec.id);
              return (
                <Link
                  key={sec.id}
                  to={sec.path}
                  className={`flex items-center justify-between gap-2 px-3 py-1.5 rounded-lg text-xs transition-colors ${
                    active
                      ? 'bg-cyan-500/15 text-cyan-200 font-semibold border border-cyan-500/40'
                      : 'text-slate-300 hover:bg-slate-800/60 hover:text-slate-100 border border-transparent'
                  }`}
                >
                  <span className="flex items-center gap-2 min-w-0">
                    <span className="font-mono text-[10px] text-cyan-400/90 w-4 shrink-0">
                      {String(sec.number).padStart(2, '0')}
                    </span>
                    <span className="truncate">{sec.shortTitle}</span>
                  </span>
                  {done && <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />}
                </Link>
              );
            })}
          </div>
        );
      })}
    </nav>
  );

  return (
    <div className="min-h-screen bg-[#060B17] text-slate-100 nx-grid-backdrop flex flex-col">
      {/* Compact Sticky Top Header */}
      <header className="sticky top-0 z-40 h-14 border-b border-slate-800/90 bg-[#060B17]/95 backdrop-blur-md">
        <div className="h-full max-w-[1600px] mx-auto px-3 sm:px-5 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 min-w-0">
            <button
              type="button"
              onClick={() => setMobileOpen((o) => !o)}
              className="lg:hidden p-1.5 rounded-lg border border-slate-800 text-slate-200 hover:border-cyan-400"
              aria-label="Toggle studio navigation menu"
            >
              {mobileOpen ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
            </button>
            <Link to="/" className="flex items-center gap-2.5 min-w-0">
              <NexoraLogoMark />
              <div className="leading-tight min-w-0">
                <div className="text-sm font-extrabold tracking-tight text-slate-50 truncate">NEXORA</div>
                <div className="text-[10px] font-mono text-cyan-400 hidden sm:block truncate">
                  MATH 461 · ML Studio
                </div>
              </div>
            </Link>
          </div>

          {/* Quick top shortcuts on desktop */}
          <div className="hidden xl:flex items-center gap-1 text-xs">
            {[
              { label: 'ML Lab', to: '/ml-lab/intro' },
              { label: 'Math', to: '/math/linear-algebra' },
              { label: 'Random Forest', to: '/algorithms/random-forest' },
              { label: '2D Lab', to: '/viz-2d' },
              { label: '3D Lab', to: '/viz-3d' },
              { label: 'PND Capstone', to: '/pnd-dashboard' },
              { label: 'NEXORA AI', to: '/ai-assistant' },
            ].map((item) => (
              <Link
                key={item.to}
                to={item.to}
                className={`px-2.5 py-1.5 rounded-md transition-colors ${
                  location.pathname === item.to
                    ? 'text-cyan-300 bg-cyan-500/10 font-semibold'
                    : 'text-slate-300 hover:text-cyan-200'
                }`}
              >
                {item.label}
              </Link>
            ))}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setSearchOpen(true)}
              className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg bg-[#0B1326] border border-slate-700/90 text-xs text-slate-300 hover:border-cyan-400/70 transition-colors"
              aria-label="Search NEXORA sections and glossary"
            >
              <Search className="w-3.5 h-3.5 text-cyan-400" />
              <span className="hidden sm:inline">Search 22 Labs...</span>
              <kbd className="hidden md:inline font-mono text-[10px] text-slate-400 px-1.5 py-0.5 rounded bg-slate-900 border border-slate-700">
                Ctrl K
              </kbd>
            </button>

            <a
              href="./downloads/NEXORA-INTERACTIVE-ML-STUDIO.zip"
              download="NEXORA-INTERACTIVE-ML-STUDIO.zip"
              title="Download Complete GitHub-Ready ZIP Archive"
              className="hidden md:inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-cyan-500/15 border border-cyan-500/40 text-[11px] font-semibold text-cyan-200 hover:bg-cyan-500/25 transition-colors"
            >
              <span>ZIP</span>
            </a>

            <button
              type="button"
              onClick={toggleHighContrast}
              title={highContrast ? 'Switch to Midnight Navy Theme' : 'Switch to High-Contrast Accessibility Theme'}
              aria-label="Toggle high contrast theme"
              className={`p-1.5 rounded-lg border text-xs transition-colors ${
                highContrast
                  ? 'border-cyan-400 bg-cyan-500/20 text-cyan-200'
                  : 'border-slate-700/90 bg-[#0B1326] text-slate-300 hover:border-cyan-400'
              }`}
            >
              <Contrast className="w-4 h-4" />
            </button>

            <div className="hidden sm:flex items-center gap-2 pl-2 border-l border-slate-800 text-[11px] font-mono text-slate-300 tabular-nums">
              <span>{completedIds.length}/22</span>
              <div className="w-12 h-1.5 rounded-full bg-slate-800 overflow-hidden">
                <div className="h-full bg-cyan-400" style={{ width: `${completionPct}%` }} />
              </div>
            </div>
          </div>
        </div>
      </header>

      {/* Main Shell: 22-Section Sidebar + Active Workspace */}
      <div className="flex-1 max-w-[1600px] w-full mx-auto flex">
        {/* Desktop Sidebar */}
        <aside className="hidden lg:block w-64 shrink-0 border-r border-slate-800/80 bg-[#070D1D]/85 px-2.5 pt-4 sticky top-14 h-[calc(100vh-3.5rem)] overflow-y-auto">
          {renderSidebarNav()}
        </aside>

        {/* Mobile Drawer */}
        {mobileOpen && (
          <div className="fixed inset-0 z-50 lg:hidden flex">
            <div className="w-72 max-w-[85vw] bg-[#070D1D] border-r border-slate-800 h-full overflow-y-auto p-3">
              <div className="flex items-center justify-between pb-3 mb-3 border-b border-slate-800">
                <span className="text-xs font-mono text-cyan-300">NEXORA · 22 SECTIONS</span>
                <button type="button" onClick={() => setMobileOpen(false)} aria-label="Close navigation menu" className="p-1 text-slate-300">
                  <X className="w-4 h-4" />
                </button>
              </div>
              {renderSidebarNav()}
            </div>
            <button
              type="button"
              aria-label="Close backdrop"
              className="flex-1 bg-black/60"
              onClick={() => setMobileOpen(false)}
            />
          </div>
        )}

        {/* Active Section Content */}
        <main className="flex-1 min-w-0 px-4 sm:px-7 py-6 sm:py-8 flex flex-col justify-between">
          <div>{children}</div>

          {/* Section Completion + Prev/Next Stepper */}
          <div className="mt-10 pt-5 border-t border-slate-800/80 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <button
                type="button"
                onClick={() => onToggleComplete(currentSection.id)}
                className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-semibold border transition-colors ${
                  isCurrentDone
                    ? 'bg-emerald-500/15 border-emerald-400/60 text-emerald-200'
                    : 'bg-[#0B1326] border-slate-700 text-slate-200 hover:border-cyan-400'
                }`}
              >
                {isCurrentDone ? <CheckCircle2 className="w-4 h-4 text-emerald-400" /> : <Circle className="w-4 h-4 text-slate-400" />}
                {isCurrentDone ? `Section ${currentSection.number} Completed` : `Mark Section ${currentSection.number} Complete`}
              </button>

              <div className="flex items-center gap-2">
                {prevSection && (
                  <Link
                    to={prevSection.path}
                    className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-slate-800 bg-[#0B1326] text-xs text-slate-300 hover:border-cyan-400/60 hover:text-cyan-200"
                  >
                    <ChevronLeft className="w-3.5 h-3.5" />
                    <span className="hidden sm:inline">{prevSection.shortTitle}</span>
                    <span className="sm:hidden">Prev</span>
                  </Link>
                )}
                {nextSection && (
                  <Link
                    to={nextSection.path}
                    className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-cyan-500/40 bg-cyan-500/10 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/20"
                  >
                    <span className="hidden sm:inline">{nextSection.shortTitle}</span>
                    <span className="sm:hidden">Next</span>
                    <ChevronRight className="w-3.5 h-3.5" />
                  </Link>
                )}
              </div>
            </div>

            {/* Professional Academic Footer */}
            <footer className="pt-4 border-t border-slate-800/60 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 text-[11px] text-slate-400">
              <div>
                <strong className="text-slate-200">{ACADEMIC_INFO.projectTitle}</strong> · {ACADEMIC_INFO.studentName} ({ACADEMIC_INFO.rollNumber}) · {ACADEMIC_INFO.degree} ({ACADEMIC_INFO.semester})
              </div>
              <div>
                {ACADEMIC_INFO.courseCode} · Instructor: {ACADEMIC_INFO.instructor} · {ACADEMIC_INFO.departmentShort}, {ACADEMIC_INFO.university} · {ACADEMIC_INFO.session}
              </div>
            </footer>
          </div>
        </main>
      </div>

      {/* Global Search Modal (Ctrl+K) */}
      {searchOpen && (
        <div className="fixed inset-0 z-50 bg-black/70 flex items-start justify-center pt-20 px-4">
          <div className="w-full max-w-xl rounded-xl border border-slate-700 bg-[#0B1326] shadow-2xl overflow-hidden">
            <div className="flex items-center gap-2 px-4 py-3 border-b border-slate-800">
              <Search className="w-4 h-4 text-cyan-400" />
              <input
                type="text"
                autoFocus
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Jump to any of 22 studio sections or glossary terms..."
                className="flex-1 bg-transparent text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none"
              />
              <button type="button" onClick={() => setSearchOpen(false)} className="text-xs font-mono text-slate-400 hover:text-slate-200">
                ESC
              </button>
            </div>
            <div className="max-h-96 overflow-y-auto p-3 space-y-3">
              {searchResults.sections.length > 0 && (
                <div className="space-y-1">
                  <div className="px-2 text-[10px] font-mono uppercase text-slate-500">Studio Sections</div>
                  {searchResults.sections.map((sec) => (
                    <button
                      key={sec.id}
                      type="button"
                      onClick={() => {
                        navigate(sec.path);
                        setSearchOpen(false);
                        setSearchQuery('');
                      }}
                      className="w-full text-left px-3 py-2 rounded-lg hover:bg-cyan-500/10 flex items-start gap-3"
                    >
                      <span className="font-mono text-xs text-cyan-400 mt-0.5">{String(sec.number).padStart(2, '0')}</span>
                      <div>
                        <div className="text-xs font-semibold text-slate-100">{sec.title}</div>
                        <div className="text-[11px] text-slate-400">{sec.summary}</div>
                      </div>
                    </button>
                  ))}
                </div>
              )}
              {searchResults.terms.length > 0 && (
                <div className="space-y-1">
                  <div className="px-2 text-[10px] font-mono uppercase text-slate-500">Glossary Matches</div>
                  {searchResults.terms.map((t) => (
                    <button
                      key={t.term}
                      type="button"
                      onClick={() => {
                        navigate('/academic');
                        setSearchOpen(false);
                        setSearchQuery('');
                      }}
                      className="w-full text-left px-3 py-2 rounded-lg hover:bg-violet-500/10"
                    >
                      <div className="text-xs font-semibold text-violet-200">{t.term}</div>
                      <div className="text-[11px] text-slate-400 line-clamp-1">{t.definition}</div>
                    </button>
                  ))}
                </div>
              )}
              {searchResults.sections.length === 0 && searchResults.terms.length === 0 && (
                <div className="text-center py-6 text-xs text-slate-400">No matching lab sections or glossary terms.</div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Back-to-Top Floating Action */}
      {showBackToTop && (
        <button
          type="button"
          onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
          aria-label="Scroll back to top"
          className="fixed bottom-5 right-5 z-30 p-2.5 rounded-full bg-cyan-500 text-slate-950 shadow-lg hover:bg-cyan-400 transition-colors"
        >
          <ArrowUp className="w-4 h-4" />
        </button>
      )}
    </div>
  );
};
