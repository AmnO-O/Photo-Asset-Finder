import { Moon, Sun } from 'lucide-react';
import type { View } from '../core/searchUrl';

export type ThemeMode = 'light' | 'dark';

const RESEARCH_VIEWS: Array<{ id: View; label: string }> = [
  { id: 'benchmarks', label: 'Benchmarks' },
  { id: 'pipeline', label: 'Pipeline' },
  { id: 'eda', label: 'Dataset' },
];

interface TopBarProps {
  view: View;
  theme: ThemeMode;
  /** The dataset explorer needs licensed files that a public server does not have. */
  showDataset: boolean;
  onNavigate: (view: View) => void;
  onToggleTheme: () => void;
}

export function TopBar({ view, theme, showDataset, onNavigate, onToggleTheme }: TopBarProps) {
  const isResearch = RESEARCH_VIEWS.some((item) => item.id === view);
  const mainItems: Array<{ id: View; label: string; active: boolean }> = [
    { id: 'search', label: 'Search', active: view === 'search' },
    { id: 'browse', label: 'Browse', active: view === 'browse' },
    { id: 'benchmarks', label: 'Research', active: isResearch },
  ];
  const themeLabel = theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme';

  return (
    <header className="sticky top-0 z-30 border-b border-line bg-page/95 backdrop-blur-sm">
      {/* Equal side columns keep the menu in the middle of the page. */}
      <div className="mx-auto grid h-16 max-w-[1440px] grid-cols-[1fr_auto_1fr] items-center gap-2 px-4 md:px-6">
        <button
          type="button"
          onClick={() => onNavigate('search')}
          aria-label="Photo Asset Finder, go to search"
          className="flex items-center gap-2 justify-self-start rounded-md font-display text-lg font-semibold tracking-tight focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-accent"
        >
          <img src="/logo.svg" alt="" className="h-8 w-8 rounded-md" />
          <span className="hidden whitespace-nowrap sm:inline">Photo Asset Finder</span>
        </button>

        <nav aria-label="Main" className="flex h-full items-stretch">
          {mainItems.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => onNavigate(item.id)}
              aria-current={item.active ? 'page' : undefined}
              className={`border-b-2 px-2 text-sm min-[360px]:px-3 font-medium transition-colors focus-visible:outline-2 focus-visible:-outline-offset-4 focus-visible:outline-accent sm:px-5 ${
                item.active ? 'border-accent text-ink' : 'border-transparent text-muted hover:text-ink'
              }`}
            >
              {item.label}
            </button>
          ))}
        </nav>

        <button type="button" onClick={onToggleTheme} aria-label={themeLabel} title={themeLabel} className="btn w-10 justify-self-end px-0!">
          {theme === 'dark' ? <Sun className="h-4 w-4" aria-hidden="true" /> : <Moon className="h-4 w-4" aria-hidden="true" />}
        </button>
      </div>

      {isResearch && (
        <nav aria-label="Research" className="border-t border-line">
          <div className="mx-auto flex max-w-[1440px] gap-2 px-4 py-2 md:px-6">
            {RESEARCH_VIEWS.filter((item) => item.id !== 'eda' || showDataset).map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => onNavigate(item.id)}
                aria-current={view === item.id ? 'page' : undefined}
                className={`chip py-1.5! text-xs! ${view === item.id ? 'chip-active' : ''}`}
              >
                {item.label}
              </button>
            ))}
          </div>
        </nav>
      )}
    </header>
  );
}
