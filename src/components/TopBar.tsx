import { useState } from 'react';
import { Menu, Moon, Sun, X } from 'lucide-react';

export type ActiveTab = 'studio' | 'eda' | 'gallery' | 'benchmarks' | 'pipeline';
export type ThemeMode = 'light' | 'dark';

interface TopBarProps {
  activeTab: ActiveTab;
  theme: ThemeMode;
  onSelectTab: (tab: ActiveTab) => void;
  onToggleTheme: () => void;
  onTriggerUpload: () => void;
  hiddenTabs?: ActiveTab[];
}

const NAV_ITEMS: Array<{ id: ActiveTab; label: string }> = [
  { id: 'studio', label: 'Studio' },
  { id: 'eda', label: 'EDA' },
  { id: 'gallery', label: 'Gallery' },
  { id: 'benchmarks', label: 'Benchmarks' },
  { id: 'pipeline', label: 'Pipeline' },
];

export function TopBar({
  activeTab,
  theme,
  onSelectTab,
  onToggleTheme,
  onTriggerUpload,
  hiddenTabs = [],
}: TopBarProps) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const visibleItems = NAV_ITEMS.filter((item) => !hiddenTabs.includes(item.id));

  function handleNavClick(tab: ActiveTab) {
    onSelectTab(tab);
    setMobileOpen(false);
  }

  return (
    <header className="sticky top-0 z-30 border-b border-[#E0E0E7] bg-[#F6F6F8]/95 backdrop-blur-sm dark:border-[#24242C] dark:bg-[#0A0A0C]/95">
      <div className="mx-auto flex max-w-[1440px] items-center justify-between gap-4 px-4 py-3.5 md:gap-8 md:px-6">
        {/* Zone 1: Single-element Brand Wordmark */}
        <button
          type="button"
          onClick={() => handleNavClick('studio')}
          className="flex shrink-0 items-center gap-2 whitespace-nowrap font-['Outfit'] text-lg font-semibold tracking-tight text-[#111114] transition-colors hover:text-[#9A6700] focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#F2B705] dark:text-[#F4F4F6] dark:hover:text-[#F2B705]"
        >
          <img src="/logo.svg" alt="" aria-hidden="true" className="h-7 w-7 shrink-0 rounded-md" />
          Photo Asset Finder
        </button>

        {/* Zone 2: 4 Single-line Navigation Links (desktop) */}
        <nav aria-label="Primary navigation" className="hidden items-center gap-6 md:flex">
          {visibleItems.map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleNavClick(item.id)}
                aria-current={isActive ? 'page' : undefined}
                className={`relative whitespace-nowrap shrink-0 py-1.5 text-sm font-medium transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#F2B705] ${
                  isActive
                    ? 'text-[#111114] dark:text-[#F4F4F6]'
                    : 'text-[#686875] hover:text-[#111114] dark:text-[#9CA3AF] dark:hover:text-[#F4F4F6]'
                }`}
              >
                {item.label}
                {isActive && (
                  <span
                    aria-hidden="true"
                    className="animate-fade-in absolute inset-x-0 -bottom-[15px] h-[2px] rounded-full bg-[#D99B00] dark:bg-[#F2B705]"
                  />
                )}
              </button>
            );
          })}
        </nav>

        {/* Zone 3: Theme Toggle + Primary Action + Mobile Menu Trigger */}
        <div className="flex items-center gap-2.5 shrink-0">
          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
            title={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
            className="flex h-9 w-9 items-center justify-center rounded-lg border border-[#DCDCE4] bg-white text-[#4B4B57] transition-colors duration-150 hover:border-[#D99B00] hover:text-[#111114] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#F2B705] dark:border-[#24242C] dark:bg-[#131317] dark:text-[#D4D4D8] dark:hover:border-[#F2B705] dark:hover:text-[#F2B705]"
          >
            {theme === 'dark' ? (
              <Sun className="h-4 w-4" aria-hidden="true" />
            ) : (
              <Moon className="h-4 w-4" aria-hidden="true" />
            )}
          </button>

          <button
            type="button"
            onClick={() => {
              setMobileOpen(false);
              onTriggerUpload();
            }}
            className="hidden shrink-0 rounded-lg bg-[#F2B705] px-3.5 py-2 text-xs font-semibold whitespace-nowrap text-[#0A0A0C] shadow-[0_8px_20px_-14px_rgba(242,183,5,0.95)] transition-all duration-150 hover:bg-[#E5AC04] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#F2B705] dark:hover:bg-[#FACC15] sm:block md:px-4"
          >
            Upload Assets
          </button>

          <button
            type="button"
            onClick={() => setMobileOpen((prev) => !prev)}
            aria-expanded={mobileOpen}
            aria-label={mobileOpen ? 'Close navigation menu' : 'Open navigation menu'}
            className="flex h-9 w-9 items-center justify-center rounded-lg border border-[#DCDCE4] bg-white text-[#4B4B57] transition-colors hover:border-[#D99B00] hover:text-[#111114] md:hidden dark:border-[#24242C] dark:bg-[#131317] dark:text-[#D4D4D8] dark:hover:border-[#F2B705] dark:hover:text-[#F4F4F6]"
          >
            {mobileOpen ? <X className="h-4 w-4" aria-hidden="true" /> : <Menu className="h-4 w-4" aria-hidden="true" />}
          </button>
        </div>
      </div>

      {/* Mobile Navigation Drawer */}
      {mobileOpen && (
        <nav
          aria-label="Mobile navigation"
          className="animate-slide-down border-t border-[#E0E0E7] bg-white px-4 py-3 md:hidden dark:border-[#24242C] dark:bg-[#131317]"
        >
          <div className="flex flex-col gap-1">
            {visibleItems.map((item) => {
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleNavClick(item.id)}
                  aria-current={isActive ? 'page' : undefined}
                  className={`flex w-full items-center justify-between rounded-lg px-3 py-2.5 text-left text-sm font-medium transition-colors ${
                    isActive
                      ? 'bg-[#ECECF0] text-[#9A6700] dark:bg-[#1F1F27] dark:text-[#F2B705]'
                      : 'text-[#4B4B57] hover:bg-[#F1F1F5] dark:text-[#D4D4D8] dark:hover:bg-[#1A1A20]'
                  }`}
                >
                  <span>{item.label}</span>
                </button>
              );
            })}
            <button
              type="button"
              onClick={() => {
                setMobileOpen(false);
                onTriggerUpload();
              }}
              className="mt-2 w-full rounded-lg bg-[#F2B705] px-3 py-2.5 text-sm font-semibold text-[#0A0A0C] transition-colors hover:bg-[#E5AC04] sm:hidden dark:hover:bg-[#FACC15]"
            >
              Upload Assets
            </button>
          </div>
        </nav>
      )}
    </header>
  );
}
