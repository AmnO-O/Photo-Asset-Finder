import { useEffect, useRef, useState, type RefObject } from 'react';
import { RotateCcw } from 'lucide-react';
import { queryKey, type SearchQuery } from '../core/searchUrl';
import type { BenchmarkQuery, GalleryAsset, PresetQuery, RankedMatch, RetrievalResponse } from '../core/types';
import type { PhotoActions } from '../utils/photoActions';
import { AssetVisual } from './AssetVisual';
import { BenchmarkBar, type TopKChoice } from './BenchmarkBar';
import { PhotoCard } from './PhotoCard';
import { SearchComposer, type SearchComposerProps } from './SearchComposer';
import { SketchPanel, type SketchPanelProps } from './SketchPanel';

/** Show the cold-start message only when a search is slower than a normal one. */
const SLOW_SEARCH_SECONDS = 4;

/** One finished search: what was asked and what came back. */
export interface FinishedSearch extends SearchQuery {
  key: string;
  benchmark: BenchmarkQuery | null;
  response: RetrievalResponse;
  /** Set when the app ran this search itself on first open. */
  exampleLabel?: string;
}

interface SearchViewProps {
  composer: SearchComposerProps;
  /** Set while the person draws. The panel then takes the place of the search form. */
  sketch: SketchPanelProps | null;
  shown: FinishedSearch | null;
  error: string | null;
  /** Changes when a person starts a search, so the page can move to the results. */
  scrollSignal: number;
  wantsScroll: RefObject<boolean>;
  presets: PresetQuery[];
  samples: Map<string, GalleryAsset>;
  recents: SearchQuery[];
  actions: PhotoActions;
  indexedIds: ReadonlySet<string> | null;
  onRunPreset: (preset: PresetQuery) => void;
  onRunRecent: (recent: SearchQuery) => void;
  onClearRecents: () => void;
  onInspectResult: (matches: RankedMatch[], index: number) => void;
  onInspectAsset: (asset: GalleryAsset) => void;
  onClearBenchmark: () => void;
}

/** The sketch panel takes a part of the width, so fewer photos fit in a row. */
function gridClass(narrow: boolean): string {
  return `grid grid-cols-2 gap-3 sm:grid-cols-3 md:gap-4 ${narrow ? 'xl:grid-cols-4' : 'lg:grid-cols-4 xl:grid-cols-5'}`;
}

function LoadingResults({ narrow }: { narrow: boolean }) {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const timer = window.setInterval(() => setSeconds((prev) => prev + 1), 1000);
    return () => window.clearInterval(timer);
  }, []);

  return (
    <div>
      <p role="status" className="mb-4 text-sm text-muted">
        {seconds >= SLOW_SEARCH_SECONDS
          ? 'The search model is waking up. The first search can take 1–2 minutes, later ones a few seconds.'
          : 'Searching…'}
      </p>
      <div aria-hidden="true" className={gridClass(narrow)}>
        {Array.from({ length: 10 }, (_, index) => (
          <div key={index} className="aspect-square animate-pulse rounded-xl bg-sunken" />
        ))}
      </div>
    </div>
  );
}

function describeSearch({ references, instruction }: SearchQuery): string {
  const text = instruction.trim();
  if (references.length === 0) return text;
  const photos = references.length === 1 ? 'One photo' : 'Two photos';
  return text ? text : `${photos}, no text`;
}

export function SearchView({
  composer,
  sketch,
  shown,
  error,
  scrollSignal,
  wantsScroll,
  presets,
  samples,
  recents,
  actions,
  indexedIds,
  onRunPreset,
  onRunRecent,
  onClearRecents,
  onInspectResult,
  onInspectAsset,
  onClearBenchmark,
}: SearchViewProps) {
  const resultsRef = useRef<HTMLElement>(null);
  const [topK, setTopK] = useState<TopKChoice>(10);
  const { isLoading } = composer;

  useEffect(() => {
    const results = resultsRef.current;
    if (!wantsScroll.current || !results) return;
    wantsScroll.current = false;
    // On a phone the form fills the screen, so go to the results. On a desktop both fit.
    const top = results.getBoundingClientRect().top + window.scrollY;
    if (top > window.innerHeight * 0.6) results.scrollIntoView({ block: 'start' });
    else window.scrollTo({ top: 0 });
  }, [scrollSignal, wantsScroll]);

  // People do not need the photo they searched with. A benchmark keeps the untouched ranking.
  const benchmark = shown?.benchmark ?? null;
  const usedIds = new Set(shown?.references.map((asset) => asset.id));
  const matches = !shown
    ? []
    : benchmark
      ? shown.response.matches
      : shown.response.matches.filter((match) => !usedIds.has(match.asset.id));
  const visible = benchmark ? matches.slice(0, topK) : matches;
  const targetIds = new Set(benchmark?.positiveIds);
  // While the person draws, new results replace the old ones without a loading screen.
  const isRefreshing = isLoading && sketch !== null && shown !== null;
  // Fade old photos only when the new ones take long. Otherwise they stay faded for the whole drawing.
  const [isSlow, setIsSlow] = useState(false);
  useEffect(() => {
    if (!isRefreshing) return;
    const timer = window.setTimeout(() => setIsSlow(true), 1200);
    return () => {
      window.clearTimeout(timer);
      setIsSlow(false);
    };
  }, [isRefreshing, shown]);
  const isOutdated = !sketch && shown !== null && queryKey(composer) !== queryKey(shown);
  const showStart = !isLoading && !error && !shown;
  const otherRecents = recents.filter((recent) => !shown || queryKey(recent) !== queryKey(shown));

  const top = sketch ? null : (
    <>
      <div>
        <h1 className="text-2xl font-semibold tracking-tight md:text-3xl">Find a photo</h1>
        <p className="mt-1 text-sm text-muted">Start from a photo, say what should change, or just describe what you want.</p>
      </div>

      <SearchComposer {...composer} />

      {otherRecents.length > 0 && (
        <section aria-label="Recent searches" className="flex items-center gap-3">
          <span className="shrink-0 text-xs text-muted">Recent</span>
          <div className="scroll-thin flex min-w-0 flex-1 gap-2 overflow-x-auto p-1">
            {otherRecents.map((recent) => (
              <button
                key={queryKey(recent)}
                type="button"
                onClick={() => onRunRecent(recent)}
                className="chip max-w-64 shrink-0 py-1! pr-3! pl-1.5!"
              >
                {recent.references.map((asset) => (
                  <AssetVisual key={asset.id} asset={asset} priority className="h-7 w-7 shrink-0 rounded-md" />
                ))}
                <span className="truncate pl-1">{describeSearch(recent)}</span>
              </button>
            ))}
          </div>
          <button type="button" onClick={onClearRecents} className="link shrink-0 text-xs">
            Clear
          </button>
        </section>
      )}
    </>
  );

  const results = (
    <section ref={resultsRef} aria-labelledby="results-heading" aria-busy={isLoading} className="scroll-mt-20 space-y-4">
      {showStart && sketch ? (
        <div className="flex min-h-48 flex-col items-center justify-center rounded-2xl border border-dashed border-line px-6 py-14 text-center lg:min-h-96">
          <h2 id="results-heading" className="font-semibold">
            Photos appear here while you draw
          </h2>
          <p className="mt-1 text-sm text-muted">A rough outline is enough. Colour helps too.</p>
        </div>
      ) : showStart ? (
        <>
          <h2 id="results-heading" className="text-lg font-semibold tracking-tight">
            Or start with an example
          </h2>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-3 lg:grid-cols-5">
            {presets.map((preset) => {
              const photo = samples.get(preset.referenceIds[0] ?? '');
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => onRunPreset(preset)}
                  className="group surface-card flex flex-col overflow-hidden text-left hover:border-accent-ink! focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
                >
                  {photo ? (
                    <AssetVisual asset={photo} className="aspect-[4/3] w-full" />
                  ) : (
                    <span className="flex aspect-[4/3] w-full items-center justify-center bg-sunken text-sm text-muted">Text only</span>
                  )}
                  <span className="p-3">
                    <span className="block text-sm font-semibold">{preset.label}</span>
                    <span className="mt-0.5 block text-xs text-muted">{preset.instruction}</span>
                  </span>
                </button>
              );
            })}
          </div>
        </>
      ) : (
        <>
          <div>
            <h2 id="results-heading" className="text-xl font-semibold tracking-tight">
              Results
            </h2>
            {shown && (!isLoading || isRefreshing) && !error && (
              <p role="status" className="mt-0.5 text-sm text-muted">
                {shown.exampleLabel && <>Example search: {shown.exampleLabel}. </>}
                {matches.length} closest {matches.length === 1 ? 'match' : 'matches'} from{' '}
                {shown.response.galleryCount.toLocaleString('en')} photos, ranked by BGE-VL in{' '}
                {(shown.response.latencyMs / 1000).toFixed(1)} s
              </p>
            )}
            {isOutdated && !isLoading && !error && (
              <p className="mt-1 text-sm font-medium text-accent-ink">You changed the search. Press Search to update these results.</p>
            )}
          </div>

          {error ? (
            <div role="alert" className="surface-card flex flex-col items-start gap-3 p-5">
              <div>
                <p className="font-semibold">The search did not finish</p>
                <p className="mt-1 text-sm text-muted">{error}</p>
              </div>
              <button type="button" onClick={composer.onSearch} className="btn">
                <RotateCcw className="h-4 w-4" aria-hidden="true" />
                Try again
              </button>
            </div>
          ) : isLoading && !isRefreshing ? (
            <LoadingResults narrow={sketch !== null} />
          ) : (
            <>
              {benchmark && (
                <BenchmarkBar
                  benchmark={benchmark}
                  matches={matches}
                  assetMap={samples}
                  indexedIds={indexedIds}
                  topK={topK}
                  onChangeTopK={setTopK}
                  onInspect={onInspectAsset}
                  onClear={onClearBenchmark}
                />
              )}
              {visible.length === 0 ? (
                <div className="rounded-2xl border border-dashed border-line px-6 py-14 text-center">
                  <p className="font-semibold">No photos found</p>
                  <p className="mt-1 text-sm text-muted">Try a shorter description or another photo.</p>
                </div>
              ) : (
                <div data-testid="results-grid" className={`${gridClass(sketch !== null)} transition-opacity ${isSlow ? 'opacity-60' : ''}`}>
                  {visible.map((match, index) => (
                    <PhotoCard
                      key={match.asset.id}
                      asset={match.asset}
                      actions={actions}
                      rank={index + 1}
                      badge={targetIds.has(match.asset.id) ? 'Target' : undefined}
                      onOpen={() => onInspectResult(visible, index)}
                    />
                  ))}
                </div>
              )}
            </>
          )}
        </>
      )}
    </section>
  );

  return (
    <div className="mx-auto max-w-[1440px] px-4 py-6 md:px-6 md:py-8">
      {sketch ? (
        <div className="grid items-start gap-6 lg:grid-cols-[24rem_minmax(0,1fr)] xl:grid-cols-[27rem_minmax(0,1fr)]">
          <div className="scroll-thin lg:sticky lg:top-20 lg:max-h-[calc(100dvh-6rem)] lg:overflow-y-auto">
            <SketchPanel {...sketch} />
          </div>
          {results}
        </div>
      ) : (
        <div className="space-y-6">
          {top}
          {results}
        </div>
      )}
    </div>
  );
}
