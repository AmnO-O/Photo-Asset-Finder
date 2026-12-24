import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowUpRight,
  ChevronLeft,
  ChevronRight,
  Dices,
  Loader2,
  RotateCcw,
  Search,
  Upload,
} from 'lucide-react';
import type { BenchmarkQuery, GalleryAsset } from '../core/types';
import { computePca2D, parsePinpointAnnotationsJson } from '../core/eda';
import { encodeTextInstruction, runRetrievalPipeline, tokenizeInstruction } from '../core/retrieval';
import { AssetVisual } from './AssetVisual';

const PAGE_SIZE = 9;

interface EdaViewProps {
  gallery: GalleryAsset[];
  onImportPinpointData: (queries: BenchmarkQuery[], assets: GalleryAsset[]) => void;
  onTestQueryInStudio: (query: BenchmarkQuery, assets: GalleryAsset[], useSubset: boolean) => void;
  onInspectAsset: (asset: GalleryAsset) => void;
}

type RefFilter = 'all' | '1' | '2';
type WordFilter = 'all' | 'short' | 'medium' | 'long';
type AtlasScope = 'all' | 'query';

interface DistributionBucketDto {
  key: string;
  label: string;
  count: number;
}

interface EdaPageResponse {
  source: 'local-disk' | 'bundled-sample';
  diskFile: string | null;
  attributionCount: number;
  queries: BenchmarkQuery[];
  assets: GalleryAsset[];
  offset: number;
  limit: number;
  pageIndex: number;
  pageCount: number;
  total: number;
  datasetTotal: number;
  summary: {
    totalQueries: number;
    singleRefCount: number;
    multiRefCount: number;
    avgInstructionWords: number;
    groups: DistributionBucketDto[];
    categories: DistributionBucketDto[];
    wordBuckets: DistributionBucketDto[];
  };
}

interface Filters {
  group: string;
  length: WordFilter;
  refs: RefFilter;
  search: string;
}

const DEFAULT_FILTERS: Filters = { group: 'All', length: 'all', refs: 'all', search: '' };

export function EdaView({ gallery, onImportPinpointData, onTestQueryInStudio, onInspectAsset }: EdaViewProps) {
  const jsonInputRef = useRef<HTMLInputElement>(null);
  const pendingIndexRef = useRef<number | null>(null);
  const streamRef = useRef<HTMLDivElement>(null);
  const splitRef = useRef<HTMLDivElement>(null);

  const [filters, setFilters] = useState<Filters>(DEFAULT_FILTERS);
  const [searchInput, setSearchInput] = useState('');
  const [pageIndex, setPageIndex] = useState(0);
  const [data, setData] = useState<EdaPageResponse | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [selectedQueryId, setSelectedQueryId] = useState<string>('');
  const [testWithSubset, setTestWithSubset] = useState<boolean>(false);
  const [inspectorTopK, setInspectorTopK] = useState<5 | 10>(5);
  const [atlasScope, setAtlasScope] = useState<AtlasScope>('all');
  const [hoveredAssetId, setHoveredAssetId] = useState<string | null>(null);
  const [importError, setImportError] = useState<string | null>(null);
  const [importStatus, setImportStatus] = useState<string | null>(null);

  // Resizable master-detail split (desktop only)
  const [streamWidth, setStreamWidth] = useState<number>(() => {
    if (typeof window === 'undefined') return 470;
    const saved = Number(window.localStorage.getItem('paf-eda-split'));
    return Number.isFinite(saved) && saved >= 320 ? saved : 470;
  });
  const applyStreamWidth = useCallback((next: number) => {
    const total = splitRef.current?.getBoundingClientRect().width ?? 1200;
    const maxWidth = Math.max(320, total - 400);
    const clamped = Math.min(Math.max(300, next), maxWidth);
    setStreamWidth(clamped);
    try {
      window.localStorage.setItem('paf-eda-split', String(Math.round(clamped)));
    } catch {
      // Storage can be unavailable in private mode
    }
  }, []);

  function handleSplitPointerDown(event: React.PointerEvent<HTMLDivElement>) {
    const container = splitRef.current;
    if (!container) return;
    event.preventDefault();
    const rect = container.getBoundingClientRect();

    const handleMove = (moveEvent: PointerEvent) => applyStreamWidth(moveEvent.clientX - rect.left);
    const handleUp = () => {
      window.removeEventListener('pointermove', handleMove);
      window.removeEventListener('pointerup', handleUp);
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
    };

    document.body.style.cursor = 'col-resize';
    document.body.style.userSelect = 'none';
    window.addEventListener('pointermove', handleMove);
    window.addEventListener('pointerup', handleUp);
  }

  // Debounce the free-text search so typing stays smooth.
  useEffect(() => {
    const handle = window.setTimeout(() => {
      const nextSearch = searchInput.trim();
      setFilters((prev) => {
        if (prev.search === nextSearch) return prev;
        setPageIndex(0);
        return { ...prev, search: nextSearch };
      });
    }, 280);
    return () => window.clearTimeout(handle);
  }, [searchInput]);

  const updateFilters = useCallback((patch: Partial<Filters>) => {
    setFilters((prev) => ({ ...prev, ...patch }));
    setPageIndex(0);
  }, []);

  // Fetch one page of the real data/pinpoint-dataset slice from the server.
  useEffect(() => {
    const controller = new AbortController();
    const pendingIndex = pendingIndexRef.current;
    pendingIndexRef.current = null;

    const params = new URLSearchParams({
      offset: String(pageIndex * PAGE_SIZE),
      limit: String(PAGE_SIZE),
      group: filters.group,
      length: filters.length,
      refs: filters.refs,
    });
    if (filters.search) params.set('q', filters.search);

    setIsLoading(true);
    setLoadError(null);

    fetch(`/api/pinpoint-eda?${params.toString()}`, { signal: controller.signal })
      .then(async (res) => {
        if (!res.ok) throw new Error(`Dataset request failed (HTTP ${res.status})`);
        return (await res.json()) as EdaPageResponse;
      })
      .then((page) => {
        setData(page);
        const chosen =
          (pendingIndex !== null ? page.queries[pendingIndex] : undefined) ?? page.queries[0] ?? null;
        setSelectedQueryId(chosen?.queryId ?? '');
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setLoadError(err instanceof Error ? err.message : 'Unable to load the PinPoint dataset');
      })
      .finally(() => {
        if (!controller.signal.aborted) setIsLoading(false);
      });

    return () => controller.abort();
  }, [pageIndex, filters]);

  const queries = useMemo(() => data?.queries ?? [], [data]);
  const pageAssets = useMemo(() => data?.assets ?? [], [data]);
  const summary = data?.summary;

  /** Indexed pool for diagnostics: page images plus the curated gallery as distractors. */
  const pool = useMemo(() => {
    const seen = new Set(gallery.map((asset) => asset.id));
    const merged = [...gallery];
    for (const asset of pageAssets) {
      if (seen.has(asset.id)) continue;
      seen.add(asset.id);
      merged.push(asset);
    }
    return merged;
  }, [gallery, pageAssets]);

  const assetMap = useMemo(() => new Map(pool.map((asset) => [asset.id, asset])), [pool]);

  const activeQuery = useMemo(
    () => queries.find((query) => query.queryId === selectedQueryId) ?? queries[0] ?? null,
    [queries, selectedQueryId]
  );

  const queryDiagnostics = useMemo(() => {
    const diagMap = new Map<
      string,
      {
        hitAt1: boolean;
        hitAt3: boolean;
        rr: number;
        scoreById: Map<string, number>;
        rankById: Map<string, number>;
        rankedIds: string[];
      }
    >();
    for (const query of queries) {
      const res = runRetrievalPipeline(pool, {
        referenceIds: query.referenceIds,
        instruction: query.instruction,
        mode: 'composed',
        fusion: 'attention',
        topK: pool.length,
        excludeReferences: true,
        subsetIds: testWithSubset && query.subsetIds && query.subsetIds.length > 0 ? query.subsetIds : undefined,
        enableRerank: true,
        fusionAlpha: 0.35,
      });
      const positives = new Set(query.positiveIds);
      const rankedIds = res.matches.map((match) => match.asset.id);
      const firstPositive = rankedIds.findIndex((id) => positives.has(id));
      diagMap.set(query.queryId, {
        hitAt1: firstPositive === 0,
        hitAt3: firstPositive >= 0 && firstPositive < 3,
        rr: firstPositive >= 0 ? 1 / (firstPositive + 1) : 0,
        scoreById: new Map(res.matches.map((match) => [match.asset.id, match.fusedScore])),
        rankById: new Map(res.matches.map((match) => [match.asset.id, match.rank])),
        rankedIds,
      });
    }
    return diagMap;
  }, [queries, pool, testWithSubset]);

  const sliceHitAt1 = useMemo(() => {
    if (queries.length === 0) return 0;
    let hits = 0;
    for (const query of queries) {
      if (queryDiagnostics.get(query.queryId)?.hitAt1) hits += 1;
    }
    return hits / queries.length;
  }, [queries, queryDiagnostics]);

  const pcaProjection = useMemo(() => computePca2D(pool), [pool]);

  const activeQueryRefs = useMemo(
    () =>
      activeQuery
        ? activeQuery.referenceIds
            .map((id) => assetMap.get(id))
            .filter((asset): asset is GalleryAsset => Boolean(asset))
        : [],
    [activeQuery, assetMap]
  );

  const activeQueryPositives = useMemo(
    () =>
      activeQuery
        ? activeQuery.positiveIds
            .map((id) => assetMap.get(id))
            .filter((asset): asset is GalleryAsset => Boolean(asset))
        : [],
    [activeQuery, assetMap]
  );

  const activeQueryNegatives = useMemo(() => {
    if (!activeQuery) return [];
    return (activeQuery.negativeIds ?? [])
      .map((id) => assetMap.get(id))
      .filter((asset): asset is GalleryAsset => Boolean(asset));
  }, [activeQuery, assetMap]);

  const activeRoleSets = useMemo(
    () => ({
      refs: new Set(activeQuery?.referenceIds ?? []),
      pos: new Set(activeQuery?.positiveIds ?? []),
      neg: new Set(activeQuery?.negativeIds ?? []),
    }),
    [activeQuery]
  );

  const instructionAnalysis = useMemo(() => {
    if (!activeQuery) return { tokens: [] as string[], matchedSet: new Set<string>() };
    const { matchedTerms } = encodeTextInstruction(activeQuery.instruction);
    return {
      tokens: tokenizeInstruction(activeQuery.instruction),
      matchedSet: new Set(matchedTerms.map((term) => term.toLowerCase())),
    };
  }, [activeQuery]);

  const visibleAtlasPoints = useMemo(() => {
    const base =
      atlasScope === 'all' || !activeQuery
        ? pcaProjection.points
        : pcaProjection.points.filter((point) =>
            new Set([
              ...activeQuery.referenceIds,
              ...activeQuery.positiveIds,
              ...(activeQuery.negativeIds ?? []),
            ]).has(point.assetId)
          );
    const priority = (id: string) => {
      if (activeRoleSets.refs.has(id)) return 3;
      if (activeRoleSets.pos.has(id)) return 2;
      if (activeRoleSets.neg.has(id)) return 1;
      return 0;
    };
    return [...base].sort((a, b) => priority(a.assetId) - priority(b.assetId));
  }, [atlasScope, activeQuery, pcaProjection.points, activeRoleSets]);

  const hoveredAsset = hoveredAssetId ? assetMap.get(hoveredAssetId) ?? null : null;
  const hoveredPoint = hoveredAssetId
    ? pcaProjection.points.find((point) => point.assetId === hoveredAssetId) ?? null
    : null;

  const hasActiveFilters =
    filters.group !== 'All' || filters.length !== 'all' || filters.refs !== 'all' || filters.search.length > 0;

  const pageNumber = (data?.pageIndex ?? 0) + 1;
  const pageCount = data?.pageCount ?? 1;
  const rangeStart = data ? data.offset + 1 : 0;
  const rangeEnd = data ? data.offset + data.queries.length : 0;

  function resetAllFilters() {
    setSearchInput('');
    setFilters(DEFAULT_FILTERS);
    setPageIndex(0);
  }

  function handleRandomQuery() {
    if (!data || data.total === 0) return;
    const target = Math.floor(Math.random() * data.total);
    const targetPage = Math.floor(target / PAGE_SIZE);
    const localIndex = target % PAGE_SIZE;

    if (targetPage === pageIndex) {
      const local = data.queries[localIndex];
      if (local) setSelectedQueryId(local.queryId);
      return;
    }
    pendingIndexRef.current = localIndex;
    setPageIndex(targetPage);
  }

  function handlePageChange(nextPage: number) {
    setPageIndex(Math.min(Math.max(0, nextPage), pageCount - 1));
    streamRef.current?.scrollTo({ top: 0, behavior: 'smooth' });
  }

  async function handleJsonUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setImportError(null);
    setImportStatus(null);
    try {
      const text = await file.text();
      const raw = JSON.parse(text) as unknown;
      const parsed = parsePinpointAnnotationsJson(raw, gallery);
      onImportPinpointData(parsed.queries, parsed.newAssets);
      setImportStatus(
        parsed.queries.length > 0
          ? `Imported ${parsed.queries.length} PinPoint queries and ${parsed.newAssets.length} image URLs from ${file.name}.`
          : `Parsed ${parsed.newAssets.length} PinPoint image URLs from ${file.name} into the Gallery pool.`
      );
    } catch (err) {
      setImportError(err instanceof Error ? err.message : 'Unable to parse PinPoint JSON file');
    }
  }

  const activeDiag = activeQuery ? queryDiagnostics.get(activeQuery.queryId) : undefined;

  return (
          <div className="mx-auto flex w-full max-w-[1760px] flex-col gap-2 px-6 py-3">
      {/* Header */}
      <div className="flex shrink-0 flex-col justify-between gap-2 border-b border-[#E0E0E7] pb-2 lg:flex-row lg:items-end dark:border-[#24242C]">
        <div className="animate-fade-up">
          <h1 className="font-['Outfit'] text-xl font-semibold tracking-tight text-[#111114] dark:text-[#F4F4F6]">
            PinPoint Dataset Explorer &amp; Query Anatomy
          </h1>
          <p className="mt-0.5 max-w-3xl text-[11px] text-[#686875] dark:text-[#9CA3AF]">
            Browse the licensed PinPoint slice straight from <span className="font-mono">data/</span>, page through
            annotated queries, jump to a random one, and try any query in Search.
          </p>
          <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-0.5 font-mono text-[11px] text-[#9A6700] dark:text-[#F2B705]">
            {data && (
              <>
                <span className="inline-flex items-center gap-1.5">
                  <span className="relative flex h-1.5 w-1.5">
                    <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-[#F2B705] opacity-70" />
                    <span className="relative inline-flex h-1.5 w-1.5 rounded-full bg-[#D99B00] dark:bg-[#F2B705]" />
                  </span>
                  {data.source === 'local-disk'
                    ? `${data.datasetTotal.toLocaleString()} queries · ${data.diskFile}`
                    : 'Bundled sample (local parquet not readable)'}
                </span>
                <span aria-hidden="true" className="text-[#C9C9D2] dark:text-[#2F2F38]">
                  |
                </span>
                <span className="text-[#686875] dark:text-[#9CA3AF]">
                  {data.attributionCount.toLocaleString()} attributed image URLs
                </span>
              </>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3 animate-fade-up stagger-2">
          <button
            type="button"
            onClick={handleRandomQuery}
            disabled={!data || data.total === 0}
            className="group inline-flex items-center gap-2 rounded-md bg-[#F2B705] px-4 py-2.5 text-xs font-semibold whitespace-nowrap text-[#0A0A0C] shadow-sm transition-all duration-200 hover:-translate-y-0.5 hover:bg-[#E5AC04] hover:shadow-md disabled:cursor-not-allowed disabled:opacity-40 dark:hover:bg-[#FACC15]"
          >
            <Dices className="h-4 w-4 transition-transform duration-300 group-hover:rotate-12" aria-hidden="true" />
            <span>Random Query</span>
          </button>

          <input
            ref={jsonInputRef}
            type="file"
            accept=".json,application/json"
            onChange={(e) => void handleJsonUpload(e)}
            className="hidden"
            id="pinpoint-json-upload"
          />
          <button
            type="button"
            onClick={() => jsonInputRef.current?.click()}
            className="inline-flex items-center gap-2 rounded-md border border-[#D4D4DC] bg-white px-4 py-2.5 text-xs font-medium whitespace-nowrap text-[#111114] transition-all duration-200 hover:-translate-y-0.5 hover:border-[#9A6700] hover:text-[#9A6700] dark:border-[#2A2A33] dark:bg-[#131317] dark:text-[#F4F4F6] dark:hover:border-[#F2B705] dark:hover:text-[#F2B705]"
          >
            <Upload className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Load PinPoint JSON</span>
          </button>
        </div>
      </div>

      {importError && (
        <div
          role="alert"
          className="animate-scale-in border border-[#DC2626]/40 bg-[#FEF2F2] p-4 text-sm text-[#991B1B] dark:border-[#DC2626]/50 dark:bg-[#1B1214] dark:text-[#FCA5A5]"
        >
          {importError}
        </div>
      )}

      {importStatus && (
        <div
          role="status"
          className="animate-scale-in border border-[#15803D]/30 bg-[#F0FDF4] p-4 text-sm text-[#166534] dark:border-[#4ADE80]/30 dark:bg-[#0F1E14] dark:text-[#86EFAC]"
        >
          {importStatus}
        </div>
      )}

      {loadError && (
        <div
          role="alert"
          className="animate-scale-in border border-[#DC2626]/40 bg-[#FEF2F2] p-4 text-sm text-[#991B1B] dark:border-[#DC2626]/50 dark:bg-[#1B1214] dark:text-[#FCA5A5]"
        >
          {loadError}
        </div>
      )}

      {/* Dataset Summary Strip */}
      <div className="stagger-2 grid shrink-0 animate-fade-up grid-cols-2 gap-px overflow-hidden rounded border border-[#E0E0E7] bg-[#E0E0E7] lg:grid-cols-4 dark:border-[#24242C] dark:bg-[#24242C]">
        <div className="bg-white px-3 py-1.5 transition-colors hover:bg-[#FAFAFC] dark:bg-[#131317] dark:hover:bg-[#16161B]">
          <p className="text-[11px] text-[#686875] dark:text-[#9CA3AF]">Queries in Slice</p>
          <p className="font-mono text-base font-semibold tabular-nums leading-tight text-[#111114] dark:text-[#F4F4F6]">
            {summary ? summary.totalQueries.toLocaleString() : '–'}{' '}
            <span className="text-sm font-normal text-[#686875] dark:text-[#9CA3AF]">
              / {(data?.datasetTotal ?? 0).toLocaleString()}
            </span>
          </p>
          <p className="font-mono text-[10px] tabular-nums leading-tight text-[#686875] dark:text-[#9CA3AF]">
            {summary ? `${summary.singleRefCount} 1-Ref · ${summary.multiRefCount} 2-Ref` : 'Loading slice…'}
          </p>
        </div>
        <div className="bg-white px-3 py-1.5 transition-colors hover:bg-[#FAFAFC] dark:bg-[#131317] dark:hover:bg-[#16161B]">
          <p className="text-[11px] text-[#686875] dark:text-[#9CA3AF]">Candidate Pool (this page)</p>
          <p className="font-mono text-base font-semibold tabular-nums leading-tight text-[#111114] dark:text-[#F4F4F6]">
            {pool.length.toLocaleString()}
          </p>
          <p className="text-[10px] leading-tight text-[#686875] dark:text-[#9CA3AF]">
            {pageAssets.length} dataset images + {gallery.length} gallery
          </p>
        </div>
        <div className="bg-white px-3 py-1.5 transition-colors hover:bg-[#FAFAFC] dark:bg-[#131317] dark:hover:bg-[#16161B]">
          <p className="text-[11px] text-[#686875] dark:text-[#9CA3AF]">Mean Instruction Length</p>
          <p className="font-mono text-base font-semibold tabular-nums leading-tight text-[#111114] dark:text-[#F4F4F6]">
            {summary ? summary.avgInstructionWords.toFixed(1) : '–'}{' '}
            <span className="text-sm font-normal text-[#686875] dark:text-[#9CA3AF]">words</span>
          </p>
          <p className="font-mono text-[10px] tabular-nums leading-tight text-[#686875] dark:text-[#9CA3AF]">
            {summary ? summary.wordBuckets.map((bucket) => `${bucket.count} ${bucket.label.split(' ')[0]}`).join(' · ') : '—'}
          </p>
        </div>
        <div className="bg-white px-3 py-1.5 transition-colors hover:bg-[#FAFAFC] dark:bg-[#131317] dark:hover:bg-[#16161B]">
          <p className="text-[11px] text-[#686875] dark:text-[#9CA3AF]">Page Hit@1</p>
          <p className="font-mono text-base font-semibold tabular-nums leading-tight text-[#111114] dark:text-[#F4F4F6]">
            {(sliceHitAt1 * 100).toFixed(1)}%
          </p>
          <p className="text-[10px] leading-tight text-[#686875] dark:text-[#9CA3AF]">Composed attention · α 0.35</p>
        </div>
      </div>

      {/* Slice filters */}
      <section
        aria-label="Dataset slice filters"
        className="stagger-3 shrink-0 animate-fade-up space-y-2 rounded border border-[#E0E0E7] bg-white px-3 py-2 dark:border-[#24242C] dark:bg-[#131317]"
      >
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-medium text-[#4B4B57] dark:text-[#D4D4D8]">Task Group:</span>
            <button
              type="button"
              onClick={() => updateFilters({ group: 'All' })}
              className={`rounded px-2.5 py-1 text-xs font-medium whitespace-nowrap transition-all duration-200 ${
                filters.group === 'All'
                  ? 'bg-[#F2B705] text-[#0A0A0C] shadow-sm'
                  : 'border border-[#E0E0E7] bg-[#F6F6F8] text-[#52525E] hover:-translate-y-0.5 hover:text-[#111114] dark:border-[#24242C] dark:bg-[#0A0A0C] dark:text-[#9CA3AF] dark:hover:text-[#F4F4F6]'
              }`}
            >
              All ({summary?.totalQueries ?? 0})
            </button>
            {summary?.groups.map((group) => {
              const active = filters.group === group.key;
              return (
                <button
                  key={group.key}
                  type="button"
                  onClick={() => updateFilters({ group: active ? 'All' : group.key })}
                  className={`rounded px-2.5 py-1 text-xs font-medium whitespace-nowrap transition-all duration-200 ${
                    active
                      ? 'bg-[#F2B705] text-[#0A0A0C] shadow-sm'
                      : 'border border-[#E0E0E7] bg-[#F6F6F8] text-[#52525E] hover:-translate-y-0.5 hover:text-[#111114] dark:border-[#24242C] dark:bg-[#0A0A0C] dark:text-[#9CA3AF] dark:hover:text-[#F4F4F6]'
                  }`}
                >
                  {group.label} ({group.count})
                </button>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="relative w-60">
              <Search
                className="pointer-events-none absolute top-2.5 left-2.5 h-3.5 w-3.5 text-[#686875]"
                aria-hidden="true"
              />
              <label htmlFor="eda-query-search" className="sr-only">
                Search PinPoint queries
              </label>
              <input
                id="eda-query-search"
                type="search"
                value={searchInput}
                onChange={(e) => setSearchInput(e.target.value)}
                placeholder="Search ID, instruction, group…"
                className="w-full rounded-md border border-[#D4D4DC] bg-[#F6F6F8] py-1.5 pr-3 pl-8 text-xs text-[#111114] transition-colors placeholder:text-[#686875] focus:border-[#D99B00] focus:outline-none dark:border-[#2A2A33] dark:bg-[#0A0A0C] dark:text-[#F4F4F6] dark:placeholder:text-[#71717A] dark:focus:border-[#F2B705]"
              />
            </div>

            {hasActiveFilters && (
              <button
                type="button"
                onClick={resetAllFilters}
                className="inline-flex animate-scale-in items-center gap-1.5 rounded-md border border-[#D4D4DC] bg-[#F6F6F8] px-2.5 py-1.5 text-xs font-medium whitespace-nowrap text-[#4B4B57] transition-colors hover:border-[#9A6700] hover:text-[#111114] dark:border-[#2A2A33] dark:bg-[#0A0A0C] dark:text-[#D4D4D8] dark:hover:border-[#F2B705] dark:hover:text-[#F4F4F6]"
              >
                <RotateCcw className="h-3 w-3" aria-hidden="true" />
                <span>Reset</span>
              </button>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-x-6 gap-y-1.5 border-t border-[#E0E0E7] pt-1.5 text-xs dark:border-[#24242C]">
          <div className="flex items-center gap-1.5">
            <span className="text-[#686875] dark:text-[#9CA3AF]">Refs:</span>
            {(['all', '1', '2'] as RefFilter[]).map((ref) => (
              <button
                key={ref}
                type="button"
                onClick={() => updateFilters({ refs: ref })}
                className={`rounded px-2 py-1 font-mono text-[11px] whitespace-nowrap transition-colors ${
                  filters.refs === ref
                    ? 'bg-[#111114] text-white dark:bg-[#F2B705] dark:text-[#0A0A0C]'
                    : 'text-[#52525E] hover:bg-[#ECECF0] dark:text-[#9CA3AF] dark:hover:bg-[#1E1E26]'
                }`}
              >
                {ref === 'all' ? 'All' : `${ref} Ref${ref === '2' ? 's' : ''}`}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-[#686875] dark:text-[#9CA3AF]">Length:</span>
            <button
              type="button"
              onClick={() => updateFilters({ length: 'all' })}
              className={`rounded px-2 py-1 font-mono text-[11px] whitespace-nowrap transition-colors ${
                filters.length === 'all'
                  ? 'bg-[#111114] text-white dark:bg-[#F2B705] dark:text-[#0A0A0C]'
                  : 'text-[#52525E] hover:bg-[#ECECF0] dark:text-[#9CA3AF] dark:hover:bg-[#1E1E26]'
              }`}
            >
              All
            </button>
            {summary?.wordBuckets.map((bucket) => (
              <button
                key={bucket.key}
                type="button"
                onClick={() => updateFilters({ length: bucket.key as WordFilter })}
                className={`rounded px-2 py-1 font-mono text-[11px] whitespace-nowrap transition-colors ${
                  filters.length === bucket.key
                    ? 'bg-[#111114] text-white dark:bg-[#F2B705] dark:text-[#0A0A0C]'
                    : 'text-[#52525E] hover:bg-[#ECECF0] dark:text-[#9CA3AF] dark:hover:bg-[#1E1E26]'
                }`}
              >
                {bucket.label} ({bucket.count})
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* Master-detail split: both panes scroll on their own, divider is draggable */}
      <div ref={splitRef} className="flex flex-col gap-4 lg:h-[calc(100vh-250px)] lg:min-h-[600px] lg:flex-row lg:gap-0">
        {/* Query stream with pagination */}
        <section
          aria-label="Filtered query stream"
          style={{ '--paf-stream-w': `${streamWidth}px` } as React.CSSProperties}
          className="eda-stream-pane stagger-4 flex max-h-[72vh] min-h-0 animate-fade-up flex-col overflow-hidden rounded border border-[#E0E0E7] bg-white lg:max-h-none lg:flex-none dark:border-[#24242C] dark:bg-[#131317]"
        >
          <div className="flex items-center justify-between gap-3 border-b border-[#E0E0E7] px-5 py-3.5 dark:border-[#24242C]">
            <div>
              <h2 className="font-['Outfit'] text-base font-semibold text-[#111114] dark:text-[#F4F4F6]">
                Query Stream
              </h2>
              <p className="mt-0.5 font-mono text-[11px] tabular-nums text-[#686875] dark:text-[#9CA3AF]">
                {data ? `${rangeStart}–${rangeEnd} of ${data.total.toLocaleString()}` : 'loading…'}
                {isLoading && <span className="ml-2 text-[#9A6700] dark:text-[#F2B705]">syncing…</span>}
              </p>
            </div>
            <button
              type="button"
              onClick={handleRandomQuery}
              disabled={!data || data.total === 0}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#D4D4DC] bg-[#F6F6F8] px-2.5 py-1.5 text-[11px] font-medium whitespace-nowrap text-[#4B4B57] transition-all duration-200 hover:-translate-y-0.5 hover:border-[#9A6700] hover:text-[#9A6700] disabled:opacity-40 dark:border-[#2A2A33] dark:bg-[#0A0A0C] dark:text-[#D4D4D8] dark:hover:border-[#F2B705] dark:hover:text-[#F2B705]"
            >
              <Dices className="h-3.5 w-3.5" aria-hidden="true" />
              Shuffle
            </button>
          </div>

          {isLoading && !data ? (
            <div className="divide-y divide-[#E0E0E7] dark:divide-[#24242C]">
              {Array.from({ length: 6 }).map((_, idx) => (
                <div key={idx} className="space-y-2 px-5 py-4">
                  <div className="shimmer-bar h-3 w-1/3 rounded bg-[#ECECF0] dark:bg-[#18181D]" />
                  <div className="shimmer-bar h-3 w-4/5 rounded bg-[#ECECF0] dark:bg-[#18181D]" />
                </div>
              ))}
            </div>
          ) : queries.length === 0 ? (
            <div className="p-10 text-center">
              <p className="text-sm font-medium text-[#111114] dark:text-[#F4F4F6]">No queries match these filters</p>
              <p className="mt-1 text-xs text-[#686875] dark:text-[#9CA3AF]">
                Broaden the task group, reference count, or instruction length slice.
              </p>
              <button
                type="button"
                onClick={resetAllFilters}
                className="mt-4 rounded-md bg-[#F2B705] px-4 py-2 text-xs font-semibold text-[#0A0A0C] transition-colors hover:bg-[#E5AC04]"
              >
                Clear All Filters
              </button>
            </div>
          ) : (
            <div
              ref={streamRef}
              key={`stream-${data?.offset ?? 0}-${data?.queries[0]?.queryId ?? 'empty'}`}
              className="scroll-thin min-h-0 flex-1 divide-y divide-[#E0E0E7] overflow-y-auto dark:divide-[#24242C]"
            >
              {queries.map((query, idx) => {
                const isSelected = activeQuery?.queryId === query.queryId;
                const diag = queryDiagnostics.get(query.queryId);
                return (
                  <button
                    key={query.queryId}
                    type="button"
                    onClick={() => setSelectedQueryId(query.queryId)}
                    aria-pressed={isSelected}
                    style={{ animationDelay: `${idx * 30}ms` }}
                    className={`relative block w-full animate-fade-up px-5 py-3.5 text-left transition-colors duration-200 ${
                      isSelected
                        ? 'bg-[#FFFBEB] dark:bg-[#1E1A0E]'
                        : 'hover:bg-[#F6F6F8] dark:hover:bg-[#18181E]'
                    }`}
                  >
                    {isSelected && (
                      <span
                        aria-hidden="true"
                        className="absolute inset-y-0 left-0 w-[3px] bg-[#F2B705] animate-fade-in"
                      />
                    )}
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-xs font-medium tabular-nums text-[#111114] dark:text-[#F4F4F6]">
                        {query.queryId}
                      </span>
                      <span
                        className={`rounded px-1.5 py-0.5 font-mono text-[10px] tabular-nums ${
                          diag?.hitAt1
                            ? 'bg-[#15803D]/10 text-[#15803D] dark:bg-[#4ADE80]/10 dark:text-[#4ADE80]'
                            : diag?.hitAt3
                              ? 'bg-[#B45309]/10 text-[#B45309] dark:bg-[#FBBF24]/10 dark:text-[#FBBF24]'
                              : 'bg-[#DC2626]/10 text-[#DC2626] dark:bg-[#F87171]/10 dark:text-[#F87171]'
                        }`}
                      >
                        {diag?.hitAt1 ? 'Hit@1' : diag?.hitAt3 ? 'Hit@3' : 'Miss'} · RR{' '}
                        {(diag?.rr ?? 0).toFixed(2)}
                      </span>
                    </div>

                    <p className="mt-1.5 line-clamp-2 text-xs leading-relaxed text-[#4B4B57] dark:text-[#D4D4D8]">
                      {query.instruction}
                    </p>

                    <div className="mt-2 flex flex-wrap items-center gap-2 font-mono text-[11px] text-[#686875] dark:text-[#9CA3AF]">
                      <span>{query.group}</span>
                      <span aria-hidden="true">·</span>
                      <span>
                        {query.referenceIds.length} Ref{query.referenceIds.length > 1 ? 's' : ''}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span>+{query.positiveIds.length} pos</span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}

          {/* Pagination */}
          <div className="mt-auto flex items-center justify-between gap-3 border-t border-[#E0E0E7] px-4 py-3 dark:border-[#24242C]">
            <span className="font-mono text-[11px] tabular-nums text-[#686875] dark:text-[#9CA3AF]">
              Page
            </span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => handlePageChange(pageIndex - 1)}
                disabled={pageIndex <= 0 || isLoading}
                aria-label="Previous page"
                className="flex h-7 w-7 items-center justify-center rounded border border-[#D4D4DC] bg-white text-[#4B4B57] transition-all duration-200 hover:-translate-x-0.5 hover:border-[#9A6700] hover:text-[#111114] disabled:cursor-not-allowed disabled:opacity-35 disabled:hover:translate-x-0 dark:border-[#2A2A33] dark:bg-[#131317] dark:text-[#D4D4D8] dark:hover:border-[#F2B705] dark:hover:text-[#F2B705]"
              >
                <ChevronLeft className="h-4 w-4" aria-hidden="true" />
              </button>
              <span
                aria-live="polite"
                className="flex min-w-[86px] items-center justify-center gap-1 font-mono text-xs tabular-nums text-[#111114] dark:text-[#F4F4F6]"
              >
                {isLoading ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-[#9A6700] dark:text-[#F2B705]" aria-hidden="true" />
                ) : (
                  <>
                    <span className="font-semibold">{pageNumber}</span>
                    <span className="text-[#9CA3AF] dark:text-[#9CA3AF]">/ {pageCount}</span>
                  </>
                )}
              </span>
              <button
                type="button"
                onClick={() => handlePageChange(pageIndex + 1)}
                disabled={pageIndex >= pageCount - 1 || isLoading}
                aria-label="Next page"
                className="flex h-7 w-7 items-center justify-center rounded border border-[#D4D4DC] bg-white text-[#4B4B57] transition-all duration-200 hover:translate-x-0.5 hover:border-[#9A6700] hover:text-[#111114] disabled:cursor-not-allowed disabled:opacity-35 disabled:hover:translate-x-0 dark:border-[#2A2A33] dark:bg-[#131317] dark:text-[#D4D4D8] dark:hover:border-[#F2B705] dark:hover:text-[#F2B705]"
              >
                <ChevronRight className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
          </div>
        </section>

        {/* Drag handle */}
        <div
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize query stream and inspector"
          aria-valuenow={Math.round(streamWidth)}
          tabIndex={0}
          onPointerDown={handleSplitPointerDown}
          onDoubleClick={() => applyStreamWidth(470)}
          onKeyDown={(event) => {
            if (event.key === 'ArrowLeft') {
              event.preventDefault();
              applyStreamWidth(streamWidth - 24);
            } else if (event.key === 'ArrowRight') {
              event.preventDefault();
              applyStreamWidth(streamWidth + 24);
            }
          }}
          title="Drag to resize · double-click to reset"
          className="group relative hidden w-2.5 shrink-0 cursor-col-resize touch-none items-center justify-center focus:outline-none lg:flex"
        >
          <span
            aria-hidden="true"
            className="h-full w-px bg-[#E0E0E7] transition-colors duration-200 group-hover:bg-[#D99B00] group-focus-visible:bg-[#D99B00] dark:bg-[#24242C] dark:group-hover:bg-[#F2B705] dark:group-focus-visible:bg-[#F2B705]"
          />
          <span
            aria-hidden="true"
            className="absolute top-1/2 flex h-9 w-2.5 -translate-y-1/2 flex-col items-center justify-center gap-[3px] rounded-full border border-[#E0E0E7] bg-white opacity-0 shadow-sm transition-opacity duration-200 group-hover:opacity-100 group-focus-visible:opacity-100 dark:border-[#2A2A33] dark:bg-[#131317]"
          >
            <span className="h-2.5 w-px bg-[#9CA3AF] dark:bg-[#71717A]" />
            <span className="h-2.5 w-px bg-[#9CA3AF] dark:bg-[#71717A]" />
          </span>
        </div>

        {/* Inspector + atlas */}
        <div className="scroll-thin min-w-0 flex-1 space-y-6 lg:overflow-y-auto lg:pl-6">
          <section
            aria-label="Visual triplet inspector"
            className="stagger-5 animate-fade-up border border-[#E0E0E7] bg-white p-6 dark:border-[#24242C] dark:bg-[#131317]"
          >
            {activeQuery ? (
              <div key={activeQuery.queryId} className="animate-fade-in space-y-6">
                <div className="flex flex-col justify-between gap-4 border-b border-[#E0E0E7] pb-4 sm:flex-row sm:items-center dark:border-[#24242C]">
                  <div>
                    <div className="flex flex-wrap items-center gap-2 font-mono text-xs text-[#686875] dark:text-[#9CA3AF]">
                      <span className="rounded bg-[#F2B705]/15 px-1.5 py-0.5 font-semibold text-[#9A6700] dark:text-[#F2B705]">
                        {activeQuery.queryId}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span>{activeQuery.group}</span>
                      <span aria-hidden="true">·</span>
                      <span>{activeQuery.referenceIds.length} Ref</span>
                      <span aria-hidden="true">·</span>
                      <span>{activeQuery.positiveIds.length} pos</span>
                    </div>
                    <h2 className="mt-1.5 font-['Outfit'] text-xl font-semibold text-[#111114] dark:text-[#F4F4F6]">
                      Visual Triplet Inspector
                    </h2>
                  </div>

                  <div className="flex flex-wrap items-center gap-3">
                    {activeQuery.subsetIds && activeQuery.subsetIds.length > 0 && (
                      <label className="flex cursor-pointer items-center gap-1.5 text-xs text-[#4B4B57] dark:text-[#D4D4D8]">
                        <input
                          type="checkbox"
                          checked={testWithSubset}
                          onChange={(e) => setTestWithSubset(e.target.checked)}
                          className="h-3.5 w-3.5 accent-[#D99B00] dark:accent-[#F2B705]"
                        />
                        <span>Use subset ({activeQuery.subsetIds.length})</span>
                      </label>
                    )}

                    <button
                      type="button"
                      onClick={() => onTestQueryInStudio(activeQuery, pageAssets, testWithSubset)}
                      className="group inline-flex items-center gap-1.5 rounded-md bg-[#F2B705] px-4 py-2 text-xs font-semibold whitespace-nowrap text-[#0A0A0C] transition-all duration-200 hover:-translate-y-0.5 hover:bg-[#E5AC04] hover:shadow-md dark:hover:bg-[#FACC15]"
                    >
                      <span>Try in Search</span>
                      <ArrowUpRight
                        className="h-3.5 w-3.5 transition-transform duration-200 group-hover:translate-x-0.5 group-hover:-translate-y-0.5"
                        aria-hidden="true"
                      />
                    </button>
                  </div>
                </div>

                {/* Reference + instruction */}
                <div className="grid grid-cols-1 gap-5 sm:grid-cols-12">
                  <div className="space-y-2 sm:col-span-4">
                    <span className="block text-xs font-medium text-[#4B4B57] dark:text-[#D4D4D8]">
                      Reference Image{activeQueryRefs.length > 1 ? 's' : ''} ({activeQueryRefs.length})
                    </span>
                    <div className={`grid gap-2.5 ${activeQueryRefs.length > 1 ? 'grid-cols-2' : 'grid-cols-1'}`}>
                      {activeQueryRefs.map((refAsset) => (
                        <button
                          key={refAsset.id}
                          type="button"
                          onClick={() => onInspectAsset(refAsset)}
                          className="group overflow-hidden border border-[#D4D4DC] bg-[#F6F6F8] text-left transition-all duration-300 hover:-translate-y-0.5 hover:border-[#9A6700] hover:shadow-md dark:border-[#2A2A33] dark:bg-[#0A0A0C] dark:hover:border-[#F2B705]"
                        >
                          <AssetVisual asset={refAsset} className="aspect-[4/3] w-full" />
                          <div className="truncate px-2.5 py-1.5 text-[11px] font-medium text-[#111114] dark:text-[#F4F4F6]">
                            {refAsset.title}
                          </div>
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="flex flex-col justify-between space-y-3 sm:col-span-8">
                    <div>
                      <span className="block text-xs font-medium text-[#4B4B57] dark:text-[#D4D4D8]">
                        Modification Instruction
                      </span>
                      <p className="mt-2 text-base leading-relaxed font-medium text-[#111114] dark:text-[#F4F4F6]">
                        {activeQuery.instruction}
                      </p>
                    </div>

                    <div className="border-t border-[#E0E0E7] pt-3 dark:border-[#24242C]">
                      <div className="flex items-center justify-between text-[11px] text-[#686875] dark:text-[#9CA3AF]">
                        <span>Token Anatomy</span>
                        <span className="font-mono tabular-nums">
                          {instructionAnalysis.tokens.length} tokens · {instructionAnalysis.matchedSet.size} lexicon hits
                        </span>
                      </div>
                      <p className="mt-1.5 flex flex-wrap font-mono text-xs leading-relaxed text-[#52525E] dark:text-[#A1A1AA]">
                        {instructionAnalysis.tokens.map((token, index) => {
                          const isHit = instructionAnalysis.matchedSet.has(token);
                          return (
                            <span key={`${token}-${index}`}>
                              {index > 0 && <span className="mx-1.5 text-[#D4D4DC] dark:text-[#2A2A33]">·</span>}
                              <span
                                className={
                                  isHit
                                    ? 'font-semibold text-[#9A6700] underline decoration-[#F2B705]/60 underline-offset-4 dark:text-[#F2B705]'
                                    : undefined
                                }
                              >
                                {token}
                              </span>
                            </span>
                          );
                        })}
                      </p>
                    </div>
                  </div>
                </div>

                {/* Positives */}
                <div className="space-y-3 border-t border-[#E0E0E7] pt-5 dark:border-[#24242C]">
                  <div className="flex items-center justify-between">
                    <h3 className="text-xs font-medium text-[#15803D] dark:text-[#4ADE80]">
                      Ground Truth Positives ({activeQueryPositives.length})
                    </h3>
                    <span className="font-mono text-[11px] text-[#686875] dark:text-[#9CA3AF]">
                      Achieved rank vs Top {inspectorTopK}
                    </span>
                  </div>
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
                    {activeQueryPositives.map((positive, index) => {
                      const score = activeDiag?.scoreById.get(positive.id);
                      const rank = activeDiag?.rankById.get(positive.id) ?? null;
                      const inTopK = rank !== null && rank <= inspectorTopK;
                      return (
                        <button
                          key={positive.id}
                          type="button"
                          onClick={() => onInspectAsset(positive)}
                          style={{ animationDelay: `${Math.min(index, 8) * 35}ms` }}
                          className={`group animate-fade-up overflow-hidden border bg-[#F6F6F8] text-left transition-all duration-300 hover:-translate-y-0.5 hover:shadow-md dark:bg-[#0A0A0C] ${
                            inTopK
                              ? 'border-[#15803D]/50 hover:border-[#15803D] dark:border-[#4ADE80]/40 dark:hover:border-[#4ADE80]'
                              : 'border-[#B45309]/50 hover:border-[#B45309] dark:border-[#FBBF24]/40 dark:hover:border-[#FBBF24]'
                          }`}
                        >
                          <AssetVisual asset={positive} className="aspect-[4/3] w-full" />
                          <div className="space-y-0.5 p-2.5">
                            <p className="truncate text-xs font-medium text-[#111114] dark:text-[#F4F4F6]">
                              {positive.title}
                            </p>
                            <p
                              className={`font-mono text-[11px] tabular-nums ${
                                inTopK
                                  ? 'text-[#15803D] dark:text-[#4ADE80]'
                                  : 'text-[#B45309] dark:text-[#FBBF24]'
                              }`}
                            >
                              {rank !== null ? `Rank #${rank}` : 'Unranked'}{' '}
                              {score !== undefined ? `· S2 ${score.toFixed(3)}` : ''}
                            </p>
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Retrieved Top-K */}
                <div className="space-y-3 border-t border-[#E0E0E7] pt-5 dark:border-[#24242C]">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="text-xs font-medium text-[#111114] dark:text-[#F4F4F6]">
                      Retrieved Top {inspectorTopK} Predictions
                    </h3>
                    <div className="flex items-center gap-1 rounded border border-[#E0E0E7] bg-[#ECECF0] p-0.5 dark:border-[#24242C] dark:bg-[#0A0A0C]">
                      {([5, 10] as const).map((k) => (
                        <button
                          key={k}
                          type="button"
                          onClick={() => setInspectorTopK(k)}
                          className={`rounded px-2 py-0.5 font-mono text-[11px] whitespace-nowrap transition-colors ${
                            inspectorTopK === k
                              ? 'bg-[#F2B705] font-semibold text-[#0A0A0C]'
                              : 'text-[#686875] hover:text-[#111114] dark:text-[#9CA3AF] dark:hover:text-[#F4F4F6]'
                          }`}
                        >
                          Top {k}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5">
                    {(activeDiag?.rankedIds ?? []).slice(0, inspectorTopK).map((predictedId, index) => {
                      const predicted = assetMap.get(predictedId);
                      if (!predicted) return null;
                      const isPositive = activeRoleSets.pos.has(predictedId);
                      const isNegative = activeRoleSets.neg.has(predictedId);
                      return (
                        <button
                          key={`${predictedId}-${index}`}
                          type="button"
                          onClick={() => onInspectAsset(predicted)}
                          className={`overflow-hidden border bg-[#F6F6F8] text-left transition-all duration-300 hover:-translate-y-0.5 hover:shadow-md dark:bg-[#0A0A0C] ${
                            isPositive
                              ? 'border-[#15803D] dark:border-[#4ADE80]/80'
                              : isNegative
                                ? 'border-[#B45309]/70 dark:border-[#FBBF24]/70'
                                : 'border-[#D4D4DC] hover:border-[#9A6700] dark:border-[#2A2A33] dark:hover:border-[#F2B705]'
                          }`}
                        >
                          <AssetVisual asset={predicted} className="aspect-[4/3] w-full" />
                          <div className="space-y-0.5 p-2">
                            <div className="flex items-baseline justify-between gap-1 font-mono text-[10px] tabular-nums">
                              <span className="text-[#9A6700] dark:text-[#F2B705]">#{index + 1}</span>
                              {isPositive && (
                                <span className="font-semibold text-[#15803D] dark:text-[#4ADE80]">GT</span>
                              )}
                              {!isPositive && isNegative && (
                                <span className="font-semibold text-[#B45309] dark:text-[#FBBF24]">Neg</span>
                              )}
                            </div>
                            <p className="truncate text-[11px] text-[#4B4B57] dark:text-[#D4D4D8]">
                              {predicted.title}
                            </p>
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Hard negatives */}
                {activeQueryNegatives.length > 0 && (
                  <div className="space-y-3 border-t border-[#E0E0E7] pt-5 dark:border-[#24242C]">
                    <div className="flex items-center justify-between">
                      <h3 className="text-xs font-medium text-[#B45309] dark:text-[#FBBF24]">
                        Hard Negatives &amp; Distractors ({activeQueryNegatives.length})
                      </h3>
                      <span className="font-mono text-[11px] text-[#686875] dark:text-[#9CA3AF]">
                        Competing candidates
                      </span>
                    </div>
                    <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
                      {activeQueryNegatives.map((negative) => {
                        const score = activeDiag?.scoreById.get(negative.id);
                        const rank = activeDiag?.rankById.get(negative.id);
                        return (
                          <button
                            key={negative.id}
                            type="button"
                            onClick={() => onInspectAsset(negative)}
                            className="group overflow-hidden border border-[#D4D4DC] bg-[#F6F6F8] text-left transition-all duration-300 hover:-translate-y-0.5 hover:border-[#B45309] hover:shadow-md dark:border-[#2A2A33] dark:bg-[#0A0A0C] dark:hover:border-[#FBBF24]"
                          >
                            <AssetVisual asset={negative} className="aspect-[4/3] w-full" />
                            <div className="space-y-0.5 p-2.5">
                              <p className="truncate text-xs font-medium text-[#111114] dark:text-[#F4F4F6]">
                                {negative.title}
                              </p>
                              <p className="font-mono text-[11px] tabular-nums text-[#B45309] dark:text-[#FBBF24]">
                                {rank !== undefined ? `Rank #${rank}` : 'Hard Negative'}{' '}
                                {score !== undefined ? `· S2 ${score.toFixed(3)}` : ''}
                              </p>
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="py-12 text-center text-sm text-[#686875] dark:text-[#9CA3AF]">
                {isLoading ? 'Loading query slice…' : 'Select a query from the left stream to inspect its visual triplet.'}
              </div>
            )}
          </section>

          {/* Embedding atlas */}
          <section
            aria-label="2D embedding projection atlas"
            className="stagger-6 animate-fade-up space-y-4 border border-[#E0E0E7] bg-white p-6 dark:border-[#24242C] dark:bg-[#131317]"
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-['Outfit'] text-lg font-semibold text-[#111114] dark:text-[#F4F4F6]">
                  Stage 1 Embedding Atlas (2D PCA)
                </h2>
                <p className="mt-0.5 font-mono text-xs tabular-nums text-[#686875] dark:text-[#9CA3AF]">
                  PC1 {(pcaProjection.explainedVariance[0] * 100).toFixed(1)}% · PC2{' '}
                  {(pcaProjection.explainedVariance[1] * 100).toFixed(1)}% variance · {visibleAtlasPoints.length}{' '}
                  points
                </p>
              </div>

              <div className="flex gap-1 rounded border border-[#E0E0E7] bg-[#ECECF0] p-0.5 dark:border-[#24242C] dark:bg-[#0A0A0C]">
                {(['all', 'query'] as AtlasScope[]).map((scope) => (
                  <button
                    key={scope}
                    type="button"
                    onClick={() => setAtlasScope(scope)}
                    className={`rounded px-2.5 py-1 text-xs whitespace-nowrap transition-all duration-200 ${
                      atlasScope === scope
                        ? 'bg-white text-[#111114] shadow-sm dark:bg-[#272730] dark:text-[#F4F4F6]'
                        : 'text-[#686875] hover:text-[#111114] dark:text-[#9CA3AF] dark:hover:text-[#F4F4F6]'
                    }`}
                  >
                    {scope === 'all' ? 'All Assets' : 'Active Triplet'}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 text-xs text-[#4B4B57] dark:text-[#D4D4D8]">
              <span className="inline-flex items-center gap-1.5">
                <span aria-hidden="true" className="font-mono text-[#9A6700] dark:text-[#F2B705]">
                  ■
                </span>
                <span>Query Reference</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span aria-hidden="true" className="font-mono text-[#15803D] dark:text-[#4ADE80]">
                  ◆
                </span>
                <span>Expected Positive</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span aria-hidden="true" className="font-mono text-[#B45309] dark:text-[#FBBF24]">
                  ▲
                </span>
                <span>Hard Negative</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span aria-hidden="true" className="font-mono text-[#686875] dark:text-[#9CA3AF]">
                  ●
                </span>
                <span>Gallery Pool</span>
              </span>
            </div>

            <div className="relative overflow-hidden rounded border border-[#E0E0E7] bg-[#F6F6F8] dark:border-[#24242C] dark:bg-[#0A0A0C]">
              <svg
                viewBox="0 0 640 300"
                className="block h-64 w-full select-none"
                role="img"
                aria-label="2D PCA projection of gallery embeddings"
              >
                {[0.25, 0.5, 0.75].map((fraction) => (
                  <g key={fraction}>
                    <line
                      x1={fraction * 640}
                      y1={0}
                      x2={fraction * 640}
                      y2={300}
                      className="stroke-[#E0E0E7] dark:stroke-[#1E1E26]"
                      strokeWidth="1"
                    />
                    <line
                      x1={0}
                      y1={fraction * 300}
                      x2={640}
                      y2={fraction * 300}
                      className="stroke-[#E0E0E7] dark:stroke-[#1E1E26]"
                      strokeWidth="1"
                    />
                  </g>
                ))}

                {activeQuery &&
                  activeQuery.referenceIds.map((referenceId) => {
                    const referencePoint = pcaProjection.points.find((point) => point.assetId === referenceId);
                    if (!referencePoint) return null;
                    return activeQuery.positiveIds.map((positiveId) => {
                      const positivePoint = pcaProjection.points.find((point) => point.assetId === positiveId);
                      if (!positivePoint) return null;
                      return (
                        <line
                          key={`${referenceId}-${positiveId}`}
                          x1={referencePoint.x * 640}
                          y1={(1 - referencePoint.y) * 300}
                          x2={positivePoint.x * 640}
                          y2={(1 - positivePoint.y) * 300}
                          className="stroke-[#15803D]/40 dark:stroke-[#4ADE80]/40"
                          strokeWidth="1.5"
                          strokeDasharray="4 4"
                        />
                      );
                    });
                  })}

                {visibleAtlasPoints.map((point, pointIndex) => {
                  const asset = assetMap.get(point.assetId);
                  if (!asset) return null;
                  const cx = point.x * 640;
                  const cy = (1 - point.y) * 300;
                  const isReference = activeRoleSets.refs.has(point.assetId);
                  const isPositive = activeRoleSets.pos.has(point.assetId);
                  const isNegative = activeRoleSets.neg.has(point.assetId);
                  const isHovered = hoveredAssetId === point.assetId;
                  const enterAnimation = {
                    animation: `paf-scale-in 0.4s cubic-bezier(0.22, 1, 0.36, 1) both`,
                    animationDelay: `${Math.min(pointIndex, 40) * 8}ms`,
                  };

                  const handleKey = (event: React.KeyboardEvent) => {
                    if (event.key === 'Enter' || event.key === ' ') {
                      event.preventDefault();
                      onInspectAsset(asset);
                    }
                  };

                  if (isReference) {
                    return (
                      <g
                        key={point.assetId}
                        role="button"
                        tabIndex={0}
                        aria-label={`${asset.title} (Query Reference)`}
                        className="cursor-pointer focus:outline-none"
                        onMouseEnter={() => setHoveredAssetId(point.assetId)}
                        onMouseLeave={() => setHoveredAssetId(null)}
                        onFocus={() => setHoveredAssetId(point.assetId)}
                        onBlur={() => setHoveredAssetId(null)}
                        onClick={() => onInspectAsset(asset)}
                        onKeyDown={handleKey}
                      >
                        <rect
                          x={cx - 7}
                          y={cy - 7}
                          width={14}
                          height={14}
                          style={enterAnimation}
                          className="fill-[#F2B705] stroke-[#111114] transition-all duration-200 dark:stroke-[#F4F4F6]"
                          strokeWidth={isHovered ? 2.5 : 1.5}
                        />
                        <title>{`${asset.title} (Reference)`}</title>
                      </g>
                    );
                  }

                  if (isPositive) {
                    return (
                      <g
                        key={point.assetId}
                        role="button"
                        tabIndex={0}
                        aria-label={`${asset.title} (Expected Positive)`}
                        className="cursor-pointer focus:outline-none"
                        onMouseEnter={() => setHoveredAssetId(point.assetId)}
                        onMouseLeave={() => setHoveredAssetId(null)}
                        onFocus={() => setHoveredAssetId(point.assetId)}
                        onBlur={() => setHoveredAssetId(null)}
                        onClick={() => onInspectAsset(asset)}
                        onKeyDown={handleKey}
                      >
                        <polygon
                          points={`${cx},${cy - 8} ${cx + 8},${cy} ${cx},${cy + 8} ${cx - 8},${cy}`}
                          style={enterAnimation}
                          className="fill-[#15803D] stroke-white transition-all duration-200 dark:fill-[#4ADE80] dark:stroke-[#0A0A0C]"
                          strokeWidth={isHovered ? 2.5 : 1.5}
                        />
                        <title>{`${asset.title} (Positive)`}</title>
                      </g>
                    );
                  }

                  if (isNegative) {
                    return (
                      <g
                        key={point.assetId}
                        role="button"
                        tabIndex={0}
                        aria-label={`${asset.title} (Hard Negative)`}
                        className="cursor-pointer focus:outline-none"
                        onMouseEnter={() => setHoveredAssetId(point.assetId)}
                        onMouseLeave={() => setHoveredAssetId(null)}
                        onFocus={() => setHoveredAssetId(point.assetId)}
                        onBlur={() => setHoveredAssetId(null)}
                        onClick={() => onInspectAsset(asset)}
                        onKeyDown={handleKey}
                      >
                        <polygon
                          points={`${cx},${cy - 7} ${cx + 7},${cy + 6} ${cx - 7},${cy + 6}`}
                          style={enterAnimation}
                          className="fill-[#B45309] stroke-white transition-all duration-200 dark:fill-[#FBBF24] dark:stroke-[#0A0A0C]"
                          strokeWidth={isHovered ? 2.5 : 1.5}
                        />
                        <title>{`${asset.title} (Hard Negative)`}</title>
                      </g>
                    );
                  }

                  return (
                    <circle
                      key={point.assetId}
                      role="button"
                      tabIndex={0}
                      aria-label={`${asset.title} (Gallery Pool)`}
                      cx={cx}
                      cy={cy}
                      r={isHovered ? 6.5 : 4.5}
                      style={enterAnimation}
                      className="cursor-pointer fill-[#686875]/60 stroke-white transition-all duration-200 focus:outline-none dark:fill-[#9CA3AF]/60 dark:stroke-[#0A0A0C]"
                      strokeWidth={isHovered ? 2 : 1}
                      onMouseEnter={() => setHoveredAssetId(point.assetId)}
                      onMouseLeave={() => setHoveredAssetId(null)}
                      onFocus={() => setHoveredAssetId(point.assetId)}
                      onBlur={() => setHoveredAssetId(null)}
                      onClick={() => onInspectAsset(asset)}
                      onKeyDown={handleKey}
                    >
                      <title>{asset.title}</title>
                    </circle>
                  );
                })}
              </svg>
            </div>

            <div className="flex min-h-[52px] items-center justify-between gap-4 rounded border border-[#E0E0E7] bg-[#F6F6F8] px-4 py-2.5 dark:border-[#24242C] dark:bg-[#0A0A0C]">
              {hoveredAsset && hoveredPoint ? (
                <div className="flex w-full animate-fade-in items-center justify-between gap-4">
                  <div className="flex min-w-0 items-center gap-3">
                    <div className="h-9 w-12 shrink-0 overflow-hidden rounded border border-[#D4D4DC] dark:border-[#2A2A33]">
                      <AssetVisual asset={hoveredAsset} className="h-full w-full" />
                    </div>
                    <div className="min-w-0">
                      <p className="truncate text-xs font-medium text-[#111114] dark:text-[#F4F4F6]">
                        {hoveredAsset.title}
                      </p>
                      <p className="truncate text-[11px] text-[#686875] dark:text-[#9CA3AF]">
                        {hoveredAsset.collection} · {hoveredAsset.palette}
                      </p>
                    </div>
                  </div>
                  <span className="shrink-0 font-mono text-[11px] tabular-nums text-[#686875] dark:text-[#9CA3AF]">
                    PC1 {hoveredPoint.pc1Raw.toFixed(3)} · PC2 {hoveredPoint.pc2Raw.toFixed(3)}
                  </span>
                </div>
              ) : (
                <p className="text-xs text-[#686875] dark:text-[#9CA3AF]">
                  Hover any marker in the 2D projection to preview its metadata and PCA coordinates, or click to
                  inspect.
                </p>
              )}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
