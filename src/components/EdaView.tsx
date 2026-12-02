import { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowUpRight, RotateCcw, Search, Upload } from 'lucide-react';
import type { BenchmarkQuery, GalleryAsset } from '../core/types';
import {
  computePca2D,
  getWordBucket,
  parsePinpointAnnotationsJson,
  summarizeQueryDataset,
} from '../core/eda';
import { encodeTextInstruction, runRetrievalPipeline, tokenizeInstruction } from '../core/retrieval';
import { AssetVisual } from './AssetVisual';

interface EdaViewProps {
  gallery: GalleryAsset[];
  queries: BenchmarkQuery[];
  onImportPinpointData: (queries: BenchmarkQuery[], assets: GalleryAsset[]) => void;
  onTestInStudio: (query: BenchmarkQuery, useSubset: boolean) => void;
  onInspectAsset: (asset: GalleryAsset) => void;
}

type RefFilter = 'all' | '1' | '2';
type WordFilter = 'all' | 'short' | 'medium' | 'long';
type AtlasScope = 'all' | 'query';

export function EdaView({
  gallery,
  queries,
  onImportPinpointData,
  onTestInStudio,
  onInspectAsset,
}: EdaViewProps) {
  const jsonInputRef = useRef<HTMLInputElement>(null);

  const [selectedGroup, setSelectedGroup] = useState<string>('All');
  const [selectedCategory, setSelectedCategory] = useState<string>('All');
  const [refFilter, setRefFilter] = useState<RefFilter>('all');
  const [wordFilter, setWordFilter] = useState<WordFilter>('all');
  const [searchTerm, setSearchTerm] = useState('');
  const [selectedQueryId, setSelectedQueryId] = useState<string>(queries[0]?.queryId ?? '');
  const [testWithSubset, setTestWithSubset] = useState<boolean>(false);
  const [inspectorTopK, setInspectorTopK] = useState<5 | 10>(5);
  const [atlasScope, setAtlasScope] = useState<AtlasScope>('all');
  const [hoveredAssetId, setHoveredAssetId] = useState<string | null>(null);
  const [importError, setImportError] = useState<string | null>(null);
  const [importStatus, setImportStatus] = useState<string | null>(null);
  const [diskNotice, setDiskNotice] = useState<string | null>(null);

  // Check optional backend /api/pinpoint-eda once on mount for local disk PinPoint annotations
  useEffect(() => {
    let cancelled = false;
    fetch('/api/pinpoint-eda')
      .then((r) => (r.ok ? r.json() : null))
      .then(
        (
          data: {
            source?: string;
            diskFile?: string | null;
            attributionCount?: number;
            queries?: BenchmarkQuery[];
            extraAssets?: GalleryAsset[];
          } | null
        ) => {
          if (cancelled || !data) return;
          if (data.source === 'local-disk' && data.queries && data.queries.length > 0) {
            onImportPinpointData(data.queries, data.extraAssets ?? []);
            setDiskNotice(`Loaded ${data.queries.length} queries from local ${data.diskFile}`);
          } else if (data.attributionCount && data.attributionCount > 0) {
            setDiskNotice(`${data.attributionCount.toLocaleString()} local attribution URLs detected`);
          }
        }
      )
      .catch(() => {
        // Silent fallback to bundled PinPoint & CIRR slice
      });
    return () => {
      cancelled = true;
    };
  }, [onImportPinpointData]);

  const summary = useMemo(() => summarizeQueryDataset(queries, gallery), [queries, gallery]);
  const assetMap = useMemo(() => new Map(gallery.map((a) => [a.id, a])), [gallery]);

  const filteredQueries = useMemo(() => {
    const qLower = searchTerm.trim().toLowerCase();
    return queries.filter((item) => {
      if (selectedGroup !== 'All' && item.group !== selectedGroup) return false;
      const cat = item.category ?? (item.protocol === 'cirr' ? 'CIRR Benchmark' : "Women's Fashion");
      if (selectedCategory !== 'All' && cat !== selectedCategory) return false;
      if (refFilter === '1' && item.referenceIds.length !== 1) return false;
      if (refFilter === '2' && item.referenceIds.length < 2) return false;
      if (wordFilter !== 'all' && getWordBucket(item.instruction) !== wordFilter) return false;
      if (qLower) {
        const hay = `${item.queryId} ${item.instruction} ${item.group} ${cat}`.toLowerCase();
        if (!hay.includes(qLower)) return false;
      }
      return true;
    });
  }, [queries, selectedGroup, selectedCategory, refFilter, wordFilter, searchTerm]);

  // Keep selected query synced with filtered slice
  const activeQuery = useMemo(() => {
    const found = filteredQueries.find((q) => q.queryId === selectedQueryId);
    return found ?? filteredQueries[0] ?? null;
  }, [filteredQueries, selectedQueryId]);

  // Live retrieval diagnostics per query across the indexed gallery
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
    for (const q of filteredQueries) {
      const res = runRetrievalPipeline(gallery, {
        referenceIds: q.referenceIds,
        instruction: q.instruction,
        mode: 'composed',
        fusion: 'attention',
        topK: gallery.length,
        excludeReferences: true,
        subsetIds: testWithSubset && q.subsetIds && q.subsetIds.length > 0 ? q.subsetIds : undefined,
        enableRerank: true,
        fusionAlpha: 0.35,
      });
      const posSet = new Set(q.positiveIds);
      const rankedIds = res.matches.map((m) => m.asset.id);
      const firstPosIdx = rankedIds.findIndex((id) => posSet.has(id));
      const scoreById = new Map(res.matches.map((m) => [m.asset.id, m.fusedScore]));
      const rankById = new Map(res.matches.map((m) => [m.asset.id, m.rank]));
      diagMap.set(q.queryId, {
        hitAt1: firstPosIdx === 0,
        hitAt3: firstPosIdx >= 0 && firstPosIdx < 3,
        rr: firstPosIdx >= 0 ? 1 / (firstPosIdx + 1) : 0,
        scoreById,
        rankById,
        rankedIds,
      });
    }
    return diagMap;
  }, [filteredQueries, gallery, testWithSubset]);

  const sliceHitAt1 = useMemo(() => {
    if (filteredQueries.length === 0) return 0;
    let hits = 0;
    for (const q of filteredQueries) {
      if (queryDiagnostics.get(q.queryId)?.hitAt1) hits += 1;
    }
    return hits / filteredQueries.length;
  }, [filteredQueries, queryDiagnostics]);

  const pcaProjection = useMemo(() => computePca2D(gallery), [gallery]);

  const activeQueryRefs = useMemo(
    () => (activeQuery ? activeQuery.referenceIds.map((id) => assetMap.get(id)).filter((a): a is GalleryAsset => Boolean(a)) : []),
    [activeQuery, assetMap]
  );

  const activeQueryPositives = useMemo(
    () => (activeQuery ? activeQuery.positiveIds.map((id) => assetMap.get(id)).filter((a): a is GalleryAsset => Boolean(a)) : []),
    [activeQuery, assetMap]
  );

  const activeQueryNegatives = useMemo(() => {
    if (!activeQuery) return [];
    const negIds = activeQuery.negativeIds ?? [];
    return negIds.map((id) => assetMap.get(id)).filter((a): a is GalleryAsset => Boolean(a));
  }, [activeQuery, assetMap]);

  const activeRoleSets = useMemo(() => {
    return {
      refs: new Set(activeQuery?.referenceIds ?? []),
      pos: new Set(activeQuery?.positiveIds ?? []),
      neg: new Set(activeQuery?.negativeIds ?? []),
    };
  }, [activeQuery]);

  const instructionAnalysis = useMemo(() => {
    if (!activeQuery) return { tokens: [], matchedSet: new Set<string>() };
    const { matchedTerms } = encodeTextInstruction(activeQuery.instruction);
    return {
      tokens: tokenizeInstruction(activeQuery.instruction),
      matchedSet: new Set(matchedTerms.map((t) => t.toLowerCase())),
    };
  }, [activeQuery]);

  const visibleAtlasPoints = useMemo(() => {
    const base =
      atlasScope === 'all' || !activeQuery
        ? pcaProjection.points
        : pcaProjection.points.filter((pt) =>
            new Set([
              ...activeQuery.referenceIds,
              ...activeQuery.positiveIds,
              ...(activeQuery.negativeIds ?? []),
            ]).has(pt.assetId)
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
    ? pcaProjection.points.find((p) => p.assetId === hoveredAssetId) ?? null
    : null;

  const hasActiveFilters =
    selectedGroup !== 'All' ||
    selectedCategory !== 'All' ||
    refFilter !== 'all' ||
    wordFilter !== 'all' ||
    searchTerm.trim().length > 0;

  function resetAllFilters() {
    setSelectedGroup('All');
    setSelectedCategory('All');
    setRefFilter('all');
    setWordFilter('all');
    setSearchTerm('');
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
      if (parsed.queries.length > 0) {
        setSelectedQueryId(parsed.queries[0].queryId);
        setImportStatus(
          `Imported ${parsed.queries.length} PinPoint queries and ${parsed.newAssets.length} image URLs from ${file.name}.`
        );
      } else {
        setImportStatus(
          `Parsed ${parsed.newAssets.length} PinPoint image URLs from ${file.name} into the Gallery pool.`
        );
      }
    } catch (err) {
      setImportError(err instanceof Error ? err.message : 'Unable to parse PinPoint JSON file');
    }
  }

  return (
    <div className="mx-auto max-w-[1440px] space-y-8 px-6 py-8">
      {/* Header */}
      <div className="flex flex-col justify-between gap-6 border-b border-[#E0E0E7] pb-6 lg:flex-row lg:items-end dark:border-[#24242C]">
        <div>
          <h1 className="font-['Outfit'] text-3xl font-semibold tracking-tight text-[#111114] dark:text-[#F4F4F6]">
            PinPoint Dataset Explorer &amp; Query Anatomy
          </h1>
          <p className="mt-1.5 max-w-2xl text-sm text-[#686875] dark:text-[#9CA3AF]">
            Cross-filter task slices, inspect visual reference-positive-negative triplets, map the 32-dim Stage 1 embedding space, and launch any query directly into Studio.
          </p>
          {diskNotice && (
            <p className="mt-2 font-mono text-xs text-[#9A6700] dark:text-[#F2B705]">{diskNotice}</p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-3">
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
            className="inline-flex whitespace-nowrap items-center gap-2 rounded-md border border-[#D4D4DC] bg-white px-4 py-2 text-xs font-medium text-[#111114] transition-colors hover:border-[#9A6700] hover:text-[#9A6700] dark:border-[#2A2A33] dark:bg-[#131317] dark:text-[#F4F4F6] dark:hover:border-[#F2B705] dark:hover:text-[#F2B705]"
          >
            <Upload className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Load PinPoint JSON</span>
          </button>
        </div>
      </div>

      {importError && (
        <div
          role="alert"
          className="border border-[#DC2626]/40 bg-[#FEF2F2] p-4 text-sm text-[#991B1B] dark:border-[#DC2626]/50 dark:bg-[#1B1214] dark:text-[#FCA5A5]"
        >
          {importError}
        </div>
      )}

      {importStatus && (
        <div
          role="status"
          className="border border-[#15803D]/30 bg-[#F0FDF4] p-4 text-sm text-[#166534] dark:border-[#4ADE80]/30 dark:bg-[#0F1E14] dark:text-[#86EFAC]"
        >
          {importStatus}
        </div>
      )}

      {/* 4-Column Dataset Summary Strip */}
      <div className="grid grid-cols-1 divide-y divide-[#E0E0E7] border border-[#E0E0E7] bg-white sm:grid-cols-2 sm:divide-x sm:divide-y-0 lg:grid-cols-4 dark:divide-[#24242C] dark:border-[#24242C] dark:bg-[#131317]">
        <div className="p-5">
          <p className="text-xs text-[#686875] dark:text-[#9CA3AF]">Queries in Slice</p>
          <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[#111114] dark:text-[#F4F4F6]">
            {filteredQueries.length} <span className="text-sm font-normal text-[#686875] dark:text-[#9CA3AF]">/ {summary.totalQueries}</span>
          </p>
          <p className="mt-1 font-mono text-xs tabular-nums text-[#7A7A88] dark:text-[#71717A]">
            {summary.singleRefCount} 1-Ref · {summary.multiRefCount} 2-Ref
          </p>
        </div>
        <div className="p-5">
          <p className="text-xs text-[#686875] dark:text-[#9CA3AF]">Indexed Candidate Pool</p>
          <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[#111114] dark:text-[#F4F4F6]">
            {summary.totalAssets}
          </p>
          <p className="mt-1 text-xs text-[#7A7A88] dark:text-[#71717A]">
            {summary.collections.length} visual collections
          </p>
        </div>
        <div className="p-5">
          <p className="text-xs text-[#686875] dark:text-[#9CA3AF]">Mean Instruction Length</p>
          <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[#111114] dark:text-[#F4F4F6]">
            {summary.avgInstructionWords.toFixed(1)} <span className="text-sm font-normal text-[#686875] dark:text-[#9CA3AF]">words</span>
          </p>
          <p className="mt-1 font-mono text-xs tabular-nums text-[#7A7A88] dark:text-[#71717A]">
            {summary.wordBuckets.map((b) => `${b.count} ${b.label.split(' ')[0]}`).join(' · ')}
          </p>
        </div>
        <div className="p-5">
          <p className="text-xs text-[#686875] dark:text-[#9CA3AF]">Active Slice Hit@1</p>
          <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[#111114] dark:text-[#F4F4F6]">
            {(sliceHitAt1 * 100).toFixed(1)}%
          </p>
          <p className="mt-1 text-xs text-[#7A7A88] dark:text-[#71717A]">
            Composed attention · α 0.35
          </p>
        </div>
      </div>

      {/* Interactive Slice Distribution Filters */}
      <section
        aria-label="Dataset slice filters"
        className="space-y-4 border border-[#E0E0E7] bg-white p-5 dark:border-[#24242C] dark:bg-[#131317]"
      >
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-medium text-[#4B4B57] dark:text-[#D4D4D8]">Task Group:</span>
            <button
              type="button"
              onClick={() => setSelectedGroup('All')}
              className={`whitespace-nowrap rounded px-2.5 py-1 text-xs font-medium transition-colors ${
                selectedGroup === 'All'
                  ? 'bg-[#F2B705] text-[#0A0A0C]'
                  : 'border border-[#E0E0E7] bg-[#F6F6F8] text-[#52525E] hover:text-[#111114] dark:border-[#24242C] dark:bg-[#0A0A0C] dark:text-[#9CA3AF] dark:hover:text-[#F4F4F6]'
              }`}
            >
              All ({summary.totalQueries})
            </button>
            {summary.groups.map((grp) => {
              const active = selectedGroup === grp.key;
              return (
                <button
                  key={grp.key}
                  type="button"
                  onClick={() => setSelectedGroup(active ? 'All' : grp.key)}
                  className={`whitespace-nowrap rounded px-2.5 py-1 text-xs font-medium transition-colors ${
                    active
                      ? 'bg-[#F2B705] text-[#0A0A0C]'
                      : 'border border-[#E0E0E7] bg-[#F6F6F8] text-[#52525E] hover:text-[#111114] dark:border-[#24242C] dark:bg-[#0A0A0C] dark:text-[#9CA3AF] dark:hover:text-[#F4F4F6]'
                  }`}
                >
                  {grp.label} ({grp.count})
                </button>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="relative w-60">
              <Search className="pointer-events-none absolute top-2.5 left-2.5 h-3.5 w-3.5 text-[#7A7A88]" aria-hidden="true" />
              <label htmlFor="eda-query-search" className="sr-only">
                Search PinPoint queries
              </label>
              <input
                id="eda-query-search"
                type="search"
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                placeholder="Search ID, instruction, category..."
                className="w-full border border-[#D4D4DC] bg-[#F6F6F8] py-1.5 pr-3 pl-8 text-xs text-[#111114] placeholder:text-[#7A7A88] focus:border-[#D99B00] focus:outline-none dark:border-[#2A2A33] dark:bg-[#0A0A0C] dark:text-[#F4F4F6] dark:placeholder:text-[#71717A] dark:focus:border-[#F2B705]"
              />
            </div>

            {hasActiveFilters && (
              <button
                type="button"
                onClick={resetAllFilters}
                className="inline-flex whitespace-nowrap items-center gap-1.5 rounded border border-[#D4D4DC] bg-[#F6F6F8] px-2.5 py-1.5 text-xs font-medium text-[#4B4B57] transition-colors hover:border-[#9A6700] hover:text-[#111114] dark:border-[#2A2A33] dark:bg-[#0A0A0C] dark:text-[#D4D4D8] dark:hover:border-[#F2B705] dark:hover:text-[#F4F4F6]"
              >
                <RotateCcw className="h-3 w-3" aria-hidden="true" />
                <span>Reset</span>
              </button>
            )}
          </div>
        </div>

        {/* Secondary Cross-Filters: Reference Count, Instruction Length, Category */}
        <div className="flex flex-wrap items-center gap-x-6 gap-y-2 border-t border-[#E0E0E7] pt-3 text-xs dark:border-[#24242C]">
          <div className="flex items-center gap-1.5">
            <span className="text-[#686875] dark:text-[#9CA3AF]">Refs:</span>
            {(['all', '1', '2'] as RefFilter[]).map((rf) => (
              <button
                key={rf}
                type="button"
                onClick={() => setRefFilter(rf)}
                className={`whitespace-nowrap rounded px-2 py-1 font-mono text-[11px] transition-colors ${
                  refFilter === rf
                    ? 'bg-[#111114] text-white dark:bg-[#F2B705] dark:text-[#0A0A0C]'
                    : 'text-[#52525E] hover:bg-[#ECECF0] dark:text-[#9CA3AF] dark:hover:bg-[#1E1E26]'
                }`}
              >
                {rf === 'all' ? 'All' : `${rf} Ref${rf === '2' ? 's' : ''}`}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-[#686875] dark:text-[#9CA3AF]">Length:</span>
            <button
              type="button"
              onClick={() => setWordFilter('all')}
              className={`whitespace-nowrap rounded px-2 py-1 font-mono text-[11px] transition-colors ${
                wordFilter === 'all'
                  ? 'bg-[#111114] text-white dark:bg-[#F2B705] dark:text-[#0A0A0C]'
                  : 'text-[#52525E] hover:bg-[#ECECF0] dark:text-[#9CA3AF] dark:hover:bg-[#1E1E26]'
              }`}
            >
              All
            </button>
            {summary.wordBuckets.map((wb) => (
              <button
                key={wb.key}
                type="button"
                onClick={() => setWordFilter(wb.key as WordFilter)}
                className={`whitespace-nowrap rounded px-2 py-1 font-mono text-[11px] transition-colors ${
                  wordFilter === wb.key
                    ? 'bg-[#111114] text-white dark:bg-[#F2B705] dark:text-[#0A0A0C]'
                    : 'text-[#52525E] hover:bg-[#ECECF0] dark:text-[#9CA3AF] dark:hover:bg-[#1E1E26]'
                }`}
              >
                {wb.label} ({wb.count})
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2">
            <label htmlFor="eda-category-select" className="text-[#686875] dark:text-[#9CA3AF]">
              Category:
            </label>
            <select
              id="eda-category-select"
              value={selectedCategory}
              onChange={(e) => setSelectedCategory(e.target.value)}
              className="border border-[#D4D4DC] bg-[#F6F6F8] px-2 py-1 text-xs text-[#111114] focus:border-[#D99B00] focus:outline-none dark:border-[#2A2A33] dark:bg-[#0A0A0C] dark:text-[#E4E4E7] dark:focus:border-[#F2B705]"
            >
              <option value="All">All categories</option>
              {summary.categories.map((cat) => (
                <option key={cat.key} value={cat.key}>
                  {cat.label} ({cat.count})
                </option>
              ))}
            </select>
          </div>
        </div>
      </section>

      {/* Master-Detail Split */}
      <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
        {/* Left: Query Stream */}
        <section
          aria-label="Filtered query stream"
          className="border border-[#E0E0E7] bg-white lg:col-span-5 dark:border-[#24242C] dark:bg-[#131317]"
        >
          <div className="flex items-center justify-between border-b border-[#E0E0E7] px-5 py-3.5 dark:border-[#24242C]">
            <h2 className="font-['Outfit'] text-base font-semibold text-[#111114] dark:text-[#F4F4F6]">
              Query Stream
            </h2>
            <span className="font-mono text-xs tabular-nums text-[#686875] dark:text-[#9CA3AF]">
              {filteredQueries.length} items
            </span>
          </div>

          {filteredQueries.length === 0 ? (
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
            <div className="max-h-[680px] divide-y divide-[#E0E0E7] overflow-y-auto dark:divide-[#24242C]">
              {filteredQueries.map((q) => {
                const isSelected = activeQuery?.queryId === q.queryId;
                const diag = queryDiagnostics.get(q.queryId);
                return (
                  <button
                    key={q.queryId}
                    type="button"
                    onClick={() => setSelectedQueryId(q.queryId)}
                    aria-pressed={isSelected}
                    className={`block w-full px-5 py-3.5 text-left transition-colors ${
                      isSelected
                        ? 'bg-[#FFFBEB] dark:bg-[#1E1A0E]'
                        : 'hover:bg-[#F6F6F8] dark:hover:bg-[#18181E]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-xs font-medium tabular-nums text-[#111114] dark:text-[#F4F4F6]">
                        {q.queryId}
                      </span>
                      <span
                        className={`font-mono text-[11px] tabular-nums ${
                          diag?.hitAt1
                            ? 'text-[#15803D] dark:text-[#4ADE80]'
                            : diag?.hitAt3
                              ? 'text-[#B45309] dark:text-[#FBBF24]'
                              : 'text-[#DC2626] dark:text-[#F87171]'
                        }`}
                      >
                        {diag?.hitAt1 ? 'Hit@1' : diag?.hitAt3 ? 'Hit@3' : 'Miss'} · RR {(diag?.rr ?? 0).toFixed(2)}
                      </span>
                    </div>

                    <p className="mt-1.5 line-clamp-2 text-xs leading-relaxed text-[#4B4B57] dark:text-[#D4D4D8]">
                      {q.instruction}
                    </p>

                    <div className="mt-2 flex flex-wrap items-center gap-2 font-mono text-[11px] text-[#686875] dark:text-[#9CA3AF]">
                      <span>{q.protocol.toUpperCase()}</span>
                      <span aria-hidden="true">·</span>
                      <span>{q.group}</span>
                      <span aria-hidden="true">·</span>
                      <span>{q.referenceIds.length} Ref{q.referenceIds.length > 1 ? 's' : ''}</span>
                      <span aria-hidden="true">·</span>
                      <span>+{q.positiveIds.length} pos</span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </section>

        {/* Right: Visual Triplet Inspector & 2D Embedding Atlas */}
        <div className="space-y-8 lg:col-span-7">
          {/* Visual Triplet Inspector */}
          <section
            aria-label="Visual triplet inspector"
            className="space-y-6 border border-[#E0E0E7] bg-white p-6 dark:border-[#24242C] dark:bg-[#131317]"
          >
            {activeQuery ? (
              <>
                <div className="flex flex-col justify-between gap-4 border-b border-[#E0E0E7] pb-4 sm:flex-row sm:items-center dark:border-[#24242C]">
                  <div>
                    <div className="flex flex-wrap items-center gap-2 font-mono text-xs text-[#686875] dark:text-[#9CA3AF]">
                      <span className="font-semibold text-[#111114] dark:text-[#F4F4F6]">{activeQuery.queryId}</span>
                      <span aria-hidden="true">·</span>
                      <span>{activeQuery.protocol.toUpperCase()}</span>
                      <span aria-hidden="true">·</span>
                      <span>{activeQuery.group}</span>
                      {activeQuery.category && (
                        <>
                          <span aria-hidden="true">·</span>
                          <span>{activeQuery.category}</span>
                        </>
                      )}
                    </div>
                    <h2 className="mt-1 font-['Outfit'] text-xl font-semibold text-[#111114] dark:text-[#F4F4F6]">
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
                      onClick={() => onTestInStudio(activeQuery, testWithSubset)}
                      className="inline-flex whitespace-nowrap items-center gap-1.5 rounded-md bg-[#F2B705] px-4 py-2 text-xs font-semibold text-[#0A0A0C] transition-colors hover:bg-[#E5AC04] dark:hover:bg-[#FACC15]"
                    >
                      <span>Test in Studio</span>
                      <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </div>
                </div>

                {/* Query Reference + Tokenized Instruction */}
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
                          className="group overflow-hidden border border-[#D4D4DC] bg-[#F6F6F8] text-left transition-colors hover:border-[#9A6700] dark:border-[#2A2A33] dark:bg-[#0A0A0C] dark:hover:border-[#F2B705]"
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
                      <p className="mt-1.5 font-mono text-xs leading-relaxed text-[#52525E] dark:text-[#A1A1AA]">
                        {instructionAnalysis.tokens.map((tok, i) => {
                          const isHit = instructionAnalysis.matchedSet.has(tok);
                          return (
                            <span key={`${tok}-${i}`}>
                              {i > 0 && <span className="mx-1.5 text-[#D4D4DC] dark:text-[#2A2A33]">·</span>}
                              <span
                                className={
                                  isHit
                                    ? 'font-semibold text-[#9A6700] underline decoration-[#F2B705]/60 underline-offset-4 dark:text-[#F2B705]'
                                    : undefined
                                }
                              >
                                {tok}
                              </span>
                            </span>
                          );
                        })}
                      </p>
                    </div>
                  </div>
                </div>

                {/* Expected Positives Strip */}
                <div className="space-y-3 border-t border-[#E0E0E7] pt-5 dark:border-[#24242C]">
                  <div className="flex items-center justify-between">
                    <h3 className="text-xs font-medium text-[#15803D] dark:text-[#4ADE80]">
                      Ground Truth Positives ({activeQueryPositives.length})
                    </h3>
                    <span className="font-mono text-[11px] text-[#686875] dark:text-[#9CA3AF]">
                      Achieved rank vs Top {inspectorTopK}
                    </span>
                  </div>
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                    {activeQueryPositives.map((pos) => {
                      const diag = queryDiagnostics.get(activeQuery.queryId);
                      const score = diag?.scoreById.get(pos.id);
                      const rank = diag?.rankById.get(pos.id) ?? null;
                      const inTopK = rank !== null && rank <= inspectorTopK;
                      return (
                        <button
                          key={pos.id}
                          type="button"
                          onClick={() => onInspectAsset(pos)}
                          className={`group overflow-hidden border bg-[#F6F6F8] text-left transition-colors dark:bg-[#0A0A0C] ${
                            inTopK
                              ? 'border-[#15803D]/50 hover:border-[#15803D] dark:border-[#4ADE80]/40 dark:hover:border-[#4ADE80]'
                              : 'border-[#B45309]/50 hover:border-[#B45309] dark:border-[#FBBF24]/40 dark:hover:border-[#FBBF24]'
                          }`}
                        >
                          <AssetVisual asset={pos} className="aspect-[4/3] w-full" />
                          <div className="space-y-0.5 p-2.5">
                            <p className="truncate text-xs font-medium text-[#111114] dark:text-[#F4F4F6]">
                              {pos.title}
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

                {/* Retrieved Top-K Strip */}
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
                          className={`whitespace-nowrap rounded px-2 py-0.5 font-mono text-[11px] transition-colors ${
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
                    {(queryDiagnostics.get(activeQuery.queryId)?.rankedIds ?? [])
                      .slice(0, inspectorTopK)
                      .map((predId, idx) => {
                        const predAsset = assetMap.get(predId);
                        if (!predAsset) return null;
                        const isPos = activeRoleSets.pos.has(predId);
                        const isNeg = activeRoleSets.neg.has(predId);
                        return (
                          <button
                            key={`${predId}-${idx}`}
                            type="button"
                            onClick={() => onInspectAsset(predAsset)}
                            className={`overflow-hidden border bg-[#F6F6F8] text-left transition-colors dark:bg-[#0A0A0C] ${
                              isPos
                                ? 'border-[#15803D] dark:border-[#4ADE80]/80'
                                : isNeg
                                  ? 'border-[#B45309]/70 dark:border-[#FBBF24]/70'
                                  : 'border-[#D4D4DC] hover:border-[#9A6700] dark:border-[#2A2A33] dark:hover:border-[#F2B705]'
                            }`}
                          >
                            <AssetVisual asset={predAsset} className="aspect-[4/3] w-full" />
                            <div className="space-y-0.5 p-2">
                              <div className="flex items-baseline justify-between gap-1 font-mono text-[10px] tabular-nums">
                                <span className="text-[#9A6700] dark:text-[#F2B705]">#{idx + 1}</span>
                                {isPos && <span className="font-semibold text-[#15803D] dark:text-[#4ADE80]">GT</span>}
                                {!isPos && isNeg && <span className="font-semibold text-[#B45309] dark:text-[#FBBF24]">Neg</span>}
                              </div>
                              <p className="truncate text-[11px] text-[#4B4B57] dark:text-[#D4D4D8]">
                                {predAsset.title}
                              </p>
                            </div>
                          </button>
                        );
                      })}
                  </div>
                </div>

                {/* Hard Negatives Strip */}
                {activeQueryNegatives.length > 0 && (
                  <div className="space-y-3 border-t border-[#E0E0E7] pt-5 dark:border-[#24242C]">
                    <div className="flex items-center justify-between">
                      <h3 className="text-xs font-medium text-[#B45309] dark:text-[#FBBF24]">
                        Hard Negatives &amp; Distractors ({activeQueryNegatives.length})
                      </h3>
                      <span className="font-mono text-[11px] text-[#686875] dark:text-[#9CA3AF]">
                        Competing candidates in dataset
                      </span>
                    </div>
                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                      {activeQueryNegatives.map((neg) => {
                        const diag = queryDiagnostics.get(activeQuery.queryId);
                        const score = diag?.scoreById.get(neg.id);
                        const rank = diag?.rankById.get(neg.id);
                        return (
                          <button
                            key={neg.id}
                            type="button"
                            onClick={() => onInspectAsset(neg)}
                            className="group overflow-hidden border border-[#D4D4DC] bg-[#F6F6F8] text-left transition-colors hover:border-[#B45309] dark:border-[#2A2A33] dark:bg-[#0A0A0C] dark:hover:border-[#FBBF24]"
                          >
                            <AssetVisual asset={neg} className="aspect-[4/3] w-full" />
                            <div className="space-y-0.5 p-2.5">
                              <p className="truncate text-xs font-medium text-[#111114] dark:text-[#F4F4F6]">
                                {neg.title}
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
              </>
            ) : (
              <div className="py-12 text-center text-sm text-[#686875] dark:text-[#9CA3AF]">
                Select a query from the left stream to inspect its visual triplet.
              </div>
            )}
          </section>

          {/* 2D Embedding Atlas */}
          <section
            aria-label="2D embedding projection atlas"
            className="space-y-4 border border-[#E0E0E7] bg-white p-6 dark:border-[#24242C] dark:bg-[#131317]"
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-['Outfit'] text-lg font-semibold text-[#111114] dark:text-[#F4F4F6]">
                  Stage 1 Embedding Atlas (2D PCA)
                </h2>
                <p className="mt-0.5 font-mono text-xs tabular-nums text-[#686875] dark:text-[#9CA3AF]">
                  PC1 {(pcaProjection.explainedVariance[0] * 100).toFixed(1)}% · PC2{' '}
                  {(pcaProjection.explainedVariance[1] * 100).toFixed(1)}% variance · {visibleAtlasPoints.length} points
                </p>
              </div>

              <div className="flex gap-1 rounded border border-[#E0E0E7] bg-[#ECECF0] p-0.5 dark:border-[#24242C] dark:bg-[#0A0A0C]">
                {(['all', 'query'] as AtlasScope[]).map((sc) => (
                  <button
                    key={sc}
                    type="button"
                    onClick={() => setAtlasScope(sc)}
                    className={`whitespace-nowrap rounded px-2.5 py-1 text-xs transition-colors ${
                      atlasScope === sc
                        ? 'bg-white text-[#111114] shadow-xs dark:bg-[#272730] dark:text-[#F4F4F6]'
                        : 'text-[#686875] hover:text-[#111114] dark:text-[#9CA3AF] dark:hover:text-[#F4F4F6]'
                    }`}
                  >
                    {sc === 'all' ? 'All Assets' : 'Active Triplet'}
                  </button>
                ))}
              </div>
            </div>

            {/* Shape + Text Legend (accessibility: never color alone) */}
            <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 text-xs text-[#4B4B57] dark:text-[#D4D4D8]">
              <span className="inline-flex items-center gap-1.5">
                <span aria-hidden="true" className="font-mono text-[#9A6700] dark:text-[#F2B705]">■</span>
                <span>Query Reference</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span aria-hidden="true" className="font-mono text-[#15803D] dark:text-[#4ADE80]">◆</span>
                <span>Expected Positive</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span aria-hidden="true" className="font-mono text-[#B45309] dark:text-[#FBBF24]">▲</span>
                <span>Hard Negative</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span aria-hidden="true" className="font-mono text-[#686875] dark:text-[#9CA3AF]">●</span>
                <span>Gallery Pool</span>
              </span>
            </div>

            <div className="relative overflow-hidden border border-[#E0E0E7] bg-[#F6F6F8] dark:border-[#24242C] dark:bg-[#0A0A0C]">
              <svg
                viewBox="0 0 640 300"
                className="block h-64 w-full select-none"
                role="img"
                aria-label="2D PCA projection of gallery embeddings"
              >
                {/* Grid lines */}
                {[0.25, 0.5, 0.75].map((f) => (
                  <g key={f}>
                    <line
                      x1={f * 640}
                      y1={0}
                      x2={f * 640}
                      y2={300}
                      className="stroke-[#E0E0E7] dark:stroke-[#1E1E26]"
                      strokeWidth="1"
                    />
                    <line
                      x1={0}
                      y1={f * 300}
                      x2={640}
                      y2={f * 300}
                      className="stroke-[#E0E0E7] dark:stroke-[#1E1E26]"
                      strokeWidth="1"
                    />
                  </g>
                ))}

                {/* Connect Reference -> Positive vectors for active query */}
                {activeQuery &&
                  activeQuery.referenceIds.map((refId) => {
                    const refPt = pcaProjection.points.find((p) => p.assetId === refId);
                    if (!refPt) return null;
                    return activeQuery.positiveIds.map((posId) => {
                      const posPt = pcaProjection.points.find((p) => p.assetId === posId);
                      if (!posPt) return null;
                      return (
                        <line
                          key={`${refId}-${posId}`}
                          x1={refPt.x * 640}
                          y1={(1 - refPt.y) * 300}
                          x2={posPt.x * 640}
                          y2={(1 - posPt.y) * 300}
                          className="stroke-[#15803D]/50 dark:stroke-[#4ADE80]/50"
                          strokeWidth="1.5"
                          strokeDasharray="4 4"
                        />
                      );
                    });
                  })}

                {/* Plot points */}
                {visibleAtlasPoints.map((pt) => {
                  const asset = assetMap.get(pt.assetId);
                  if (!asset) return null;
                  const cx = pt.x * 640;
                  const cy = (1 - pt.y) * 300;
                  const isRef = activeRoleSets.refs.has(pt.assetId);
                  const isPos = activeRoleSets.pos.has(pt.assetId);
                  const isNeg = activeRoleSets.neg.has(pt.assetId);
                  const isHovered = hoveredAssetId === pt.assetId;

                  const handleKey = (e: React.KeyboardEvent) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      onInspectAsset(asset);
                    }
                  };

                  if (isRef) {
                    return (
                      <g
                        key={pt.assetId}
                        role="button"
                        tabIndex={0}
                        aria-label={`${asset.title} (Query Reference)`}
                        className="cursor-pointer focus:outline-none"
                        onMouseEnter={() => setHoveredAssetId(pt.assetId)}
                        onMouseLeave={() => setHoveredAssetId(null)}
                        onFocus={() => setHoveredAssetId(pt.assetId)}
                        onBlur={() => setHoveredAssetId(null)}
                        onClick={() => onInspectAsset(asset)}
                        onKeyDown={handleKey}
                      >
                        <rect
                          x={cx - 7}
                          y={cy - 7}
                          width={14}
                          height={14}
                          className="fill-[#F2B705] stroke-[#111114] dark:stroke-[#F4F4F6]"
                          strokeWidth={isHovered ? 2.5 : 1.5}
                        />
                        <title>{`${asset.title} (Reference)`}</title>
                      </g>
                    );
                  }

                  if (isPos) {
                    return (
                      <g
                        key={pt.assetId}
                        role="button"
                        tabIndex={0}
                        aria-label={`${asset.title} (Expected Positive)`}
                        className="cursor-pointer focus:outline-none"
                        onMouseEnter={() => setHoveredAssetId(pt.assetId)}
                        onMouseLeave={() => setHoveredAssetId(null)}
                        onFocus={() => setHoveredAssetId(pt.assetId)}
                        onBlur={() => setHoveredAssetId(null)}
                        onClick={() => onInspectAsset(asset)}
                        onKeyDown={handleKey}
                      >
                        <polygon
                          points={`${cx},${cy - 8} ${cx + 8},${cy} ${cx},${cy + 8} ${cx - 8},${cy}`}
                          className="fill-[#15803D] stroke-white dark:fill-[#4ADE80] dark:stroke-[#0A0A0C]"
                          strokeWidth={isHovered ? 2.5 : 1.5}
                        />
                        <title>{`${asset.title} (Positive)`}</title>
                      </g>
                    );
                  }

                  if (isNeg) {
                    return (
                      <g
                        key={pt.assetId}
                        role="button"
                        tabIndex={0}
                        aria-label={`${asset.title} (Hard Negative)`}
                        className="cursor-pointer focus:outline-none"
                        onMouseEnter={() => setHoveredAssetId(pt.assetId)}
                        onMouseLeave={() => setHoveredAssetId(null)}
                        onFocus={() => setHoveredAssetId(pt.assetId)}
                        onBlur={() => setHoveredAssetId(null)}
                        onClick={() => onInspectAsset(asset)}
                        onKeyDown={handleKey}
                      >
                        <polygon
                          points={`${cx},${cy - 7} ${cx + 7},${cy + 6} ${cx - 7},${cy + 6}`}
                          className="fill-[#B45309] stroke-white dark:fill-[#FBBF24] dark:stroke-[#0A0A0C]"
                          strokeWidth={isHovered ? 2.5 : 1.5}
                        />
                        <title>{`${asset.title} (Hard Negative)`}</title>
                      </g>
                    );
                  }

                  return (
                    <circle
                      key={pt.assetId}
                      role="button"
                      tabIndex={0}
                      aria-label={`${asset.title} (Gallery Pool)`}
                      cx={cx}
                      cy={cy}
                      r={isHovered ? 6.5 : 4.5}
                      className="cursor-pointer fill-[#686875]/70 stroke-white transition-all focus:outline-none dark:fill-[#9CA3AF]/70 dark:stroke-[#0A0A0C]"
                      strokeWidth={isHovered ? 2 : 1}
                      onMouseEnter={() => setHoveredAssetId(pt.assetId)}
                      onMouseLeave={() => setHoveredAssetId(null)}
                      onFocus={() => setHoveredAssetId(pt.assetId)}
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

            {/* Interactive Hover / Focus Readout Strip */}
            <div className="flex min-h-[52px] items-center justify-between gap-4 border border-[#E0E0E7] bg-[#F6F6F8] px-4 py-2.5 dark:border-[#24242C] dark:bg-[#0A0A0C]">
              {hoveredAsset && hoveredPoint ? (
                <div className="flex w-full items-center justify-between gap-4">
                  <div className="flex items-center gap-3 min-w-0">
                    <div className="h-9 w-12 shrink-0 overflow-hidden border border-[#D4D4DC] dark:border-[#2A2A33]">
                      <AssetVisual asset={hoveredAsset} className="h-full w-full" />
                    </div>
                    <div className="min-w-0">
                      <p className="truncate text-xs font-medium text-[#111114] dark:text-[#F4F4F6]">
                        {hoveredAsset.title}
                      </p>
                      <p className="truncate text-[11px] text-[#686875] dark:text-[#9CA3AF]">
                        {hoveredAsset.collection} · {hoveredAsset.lighting}
                      </p>
                    </div>
                  </div>
                  <span className="shrink-0 font-mono text-[11px] tabular-nums text-[#686875] dark:text-[#9CA3AF]">
                    PC1 {hoveredPoint.pc1Raw.toFixed(3)} · PC2 {hoveredPoint.pc2Raw.toFixed(3)}
                  </span>
                </div>
              ) : (
                <p className="text-xs text-[#686875] dark:text-[#9CA3AF]">
                  Hover any marker in the 2D projection to preview its plate metadata and PCA coordinates, or click to inspect.
                </p>
              )}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
