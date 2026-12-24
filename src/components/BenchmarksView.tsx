import { useMemo, useState } from 'react';
import { ChevronDown, ChevronRight, Play } from 'lucide-react';
import type { BenchmarkQuery, FusionPolicy, GalleryAsset } from '../core/types';
import { runBenchmarkSuite } from '../core/evaluate';
import { AssetVisual } from './AssetVisual';
import { canBeReference } from '../core/references';

interface BenchmarksViewProps {
  gallery: GalleryAsset[];
  queries: BenchmarkQuery[];
  onTestInStudio?: (query: BenchmarkQuery) => void;
  onInspectAsset?: (asset: GalleryAsset) => void;
}

export function BenchmarksView({
  gallery,
  queries,
  onTestInStudio,
  onInspectAsset,
}: BenchmarksViewProps) {
  const [fusion, setFusion] = useState<FusionPolicy>('attention');
  const [enableRerank, setEnableRerank] = useState(true);
  const [fusionAlpha, setFusionAlpha] = useState(0.35);
  const [protocolFilter, setProtocolFilter] = useState<'all' | 'pinpoint' | 'cirr'>('all');
  const [topKCutoff, setTopKCutoff] = useState<5 | 10>(5);
  const [expandedIds, setExpandedIds] = useState<Set<string>>(() =>
    new Set(queries[0] ? [queries[0].queryId] : [])
  );
  const [runNonce, setRunNonce] = useState(0);

  const scopedQueries = useMemo(() => {
    if (protocolFilter === 'all') return queries;
    return queries.filter((q) => q.protocol === protocolFilter);
  }, [queries, protocolFilter]);

  const summary = useMemo(() => {
    void runNonce;
    return runBenchmarkSuite(gallery, scopedQueries, {
      enableRerank,
      fusionAlpha,
      fusion,
    });
  }, [gallery, scopedQueries, enableRerank, fusionAlpha, fusion, runNonce]);

  const assetMap = useMemo(() => new Map(gallery.map((a) => [a.id, a])), [gallery]);

  function toggleRow(queryId: string) {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(queryId)) next.delete(queryId);
      else next.add(queryId);
      return next;
    });
  }

  function expandAll() {
    setExpandedIds(new Set(summary.perQuery.map((r) => r.queryId)));
  }

  function collapseAll() {
    setExpandedIds(new Set());
  }

  const kpiCards = [
    {
      label: `Recall@${topKCutoff}`,
      value: `${((summary.metrics[`Recall@${topKCutoff}`] ?? 0) * 100).toFixed(1)}%`,
      sub: `Share of ground truth in Top ${topKCutoff}`,
    },
    {
      label: `Precision@${topKCutoff}`,
      value: `${((summary.metrics[`Precision@${topKCutoff}`] ?? 0) * 100).toFixed(1)}%`,
      sub: `Positives per Top-${topKCutoff} slots`,
    },
    {
      label: `Hit@${topKCutoff}`,
      value: `${((summary.metrics[`Hit@${topKCutoff}`] ?? 0) * 100).toFixed(1)}%`,
      sub: `Queries with >=1 hit in Top ${topKCutoff}`,
    },
    {
      label: `mAP@${topKCutoff}`,
      value: (summary.metrics[`mAP@${topKCutoff}`] ?? 0).toFixed(3),
      sub: `${summary.metrics.queries ?? 0} evaluated cases`,
    },
  ];

  return (
    <div className="mx-auto max-w-[1440px] space-y-8 px-6 py-8">
      <div className="flex flex-col justify-between gap-6 border-b border-[#E0E0E7] pb-6 lg:flex-row lg:items-end dark:border-[#24242C]">
        <div>
          <h1 className="font-['Outfit'] text-3xl font-semibold tracking-tight text-[#111114] dark:text-[#F4F4F6]">
            CIRR &amp; PinPoint Evaluation Benchmarks
          </h1>
          <p className="mt-1.5 max-w-2xl text-sm text-[#686875] dark:text-[#9CA3AF]">
            Inspect Ground Truth targets alongside Top-{topKCutoff} retrieved images for every case, ranked among the sample images.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {/* Top-K Cutoff Switch */}
          <div className="flex items-center gap-1 rounded border border-[#E0E0E7] bg-[#ECECF0] p-1 dark:border-[#24242C] dark:bg-[#131317]">
            {([5, 10] as const).map((k) => (
              <button
                key={k}
                type="button"
                onClick={() => setTopKCutoff(k)}
                className={`whitespace-nowrap rounded px-3 py-1.5 font-mono text-xs transition-colors ${
                  topKCutoff === k
                    ? 'bg-[#F2B705] font-semibold text-[#0A0A0C]'
                    : 'text-[#686875] hover:text-[#111114] dark:text-[#9CA3AF] dark:hover:text-[#F4F4F6]'
                }`}
              >
                Top {k}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1 rounded border border-[#E0E0E7] bg-[#ECECF0] p-1 dark:border-[#24242C] dark:bg-[#131317]">
            {(['all', 'pinpoint', 'cirr'] as const).map((proto) => (
              <button
                key={proto}
                type="button"
                onClick={() => setProtocolFilter(proto)}
                className={`whitespace-nowrap rounded px-3 py-1.5 text-xs uppercase transition-colors ${
                  protocolFilter === proto
                    ? 'bg-white text-[#111114] shadow-xs dark:bg-[#272730] dark:text-[#F4F4F6]'
                    : 'text-[#686875] hover:text-[#111114] dark:text-[#9CA3AF] dark:hover:text-[#F4F4F6]'
                }`}
              >
                {proto === 'all' ? 'All' : proto}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1 rounded border border-[#E0E0E7] bg-[#ECECF0] p-1 dark:border-[#24242C] dark:bg-[#131317]">
            {(['mean', 'attention'] as FusionPolicy[]).map((pol) => (
              <button
                key={pol}
                type="button"
                onClick={() => setFusion(pol)}
                className={`whitespace-nowrap rounded px-3 py-1.5 text-xs capitalize transition-colors ${
                  fusion === pol
                    ? 'bg-white text-[#111114] shadow-xs dark:bg-[#272730] dark:text-[#F4F4F6]'
                    : 'text-[#686875] hover:text-[#111114] dark:text-[#9CA3AF] dark:hover:text-[#F4F4F6]'
                }`}
              >
                {pol}
              </button>
            ))}
          </div>

          <label className="flex cursor-pointer items-center gap-2 text-xs text-[#4B4B57] dark:text-[#D4D4D8]">
            <input
              type="checkbox"
              checked={enableRerank}
              onChange={(e) => setEnableRerank(e.target.checked)}
              className="h-4 w-4 accent-[#D99B00] dark:accent-[#F2B705]"
            />
            <span>Stage 2 Rerank</span>
          </label>

          {enableRerank && (
            <div className="flex items-center gap-2 text-xs">
              <label htmlFor="bench-alpha" className="text-[#686875] dark:text-[#9CA3AF]">
                α
              </label>
              <input
                id="bench-alpha"
                type="range"
                min="0"
                max="1"
                step="0.05"
                value={fusionAlpha}
                onChange={(e) => setFusionAlpha(Number(e.target.value))}
                className="w-24 accent-[#D99B00] dark:accent-[#F2B705]"
              />
              <span className="font-mono tabular-nums text-[#111114] dark:text-[#F4F4F6]">{fusionAlpha.toFixed(2)}</span>
            </div>
          )}

          <button
            type="button"
            onClick={() => setRunNonce((n) => n + 1)}
            className="flex whitespace-nowrap items-center gap-2 rounded-md bg-[#F2B705] px-4 py-2 text-xs font-semibold text-[#0A0A0C] transition-colors hover:bg-[#E5AC04] dark:hover:bg-[#FACC15]"
          >
            <Play className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Re-evaluate Suite</span>
          </button>
        </div>
      </div>

      <p className="rounded-xl border border-accent/50 bg-accent/10 px-4 py-3 text-sm">
        <strong>These are not BGE-VL scores.</strong> They come from the small demo engine in your browser, which ranks{' '}
        {gallery.length} sample images. Use “Try in Search” to run a case on the real model and its full gallery.
      </p>

      {/* 4-Column KPI Strip */}
      <div className="grid grid-cols-1 divide-y divide-[#E0E0E7] border border-[#E0E0E7] bg-white sm:grid-cols-2 sm:divide-x sm:divide-y-0 lg:grid-cols-4 dark:divide-[#24242C] dark:border-[#24242C] dark:bg-[#131317]">
        {kpiCards.map((kpi) => (
          <div key={kpi.label} className="p-6">
            <p className="text-xs text-[#686875] dark:text-[#9CA3AF]">{kpi.label}</p>
            <p className="mt-2 font-mono text-3xl font-semibold tabular-nums text-[#111114] dark:text-[#F4F4F6]">
              {kpi.value}
            </p>
            <p className="mt-1 text-xs text-[#686875] dark:text-[#9CA3AF]">{kpi.sub}</p>
          </div>
        ))}
      </div>

      {/* Per-Case Ground Truth vs Top-K Diagnostics */}
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="font-['Outfit'] text-lg font-semibold text-[#111114] dark:text-[#F4F4F6]">
            Per-Case Ground Truth &amp; Top-{topKCutoff} Predictions
          </h2>
          <div className="flex items-center gap-3 text-xs">
            <button
              type="button"
              onClick={expandAll}
              className="text-[#52525E] underline underline-offset-4 transition-colors hover:text-[#111114] dark:text-[#9CA3AF] dark:hover:text-[#F4F4F6]"
            >
              Expand all cases
            </button>
            <button
              type="button"
              onClick={collapseAll}
              className="text-[#52525E] underline underline-offset-4 transition-colors hover:text-[#111114] dark:text-[#9CA3AF] dark:hover:text-[#F4F4F6]"
            >
              Collapse all
            </button>
          </div>
        </div>

        <div className="divide-y divide-[#E0E0E7] border border-[#E0E0E7] bg-white dark:divide-[#24242C] dark:border-[#24242C] dark:bg-[#131317]">
          {summary.perQuery.map((row) => {
            const sourceQuery = scopedQueries.find((q) => q.queryId === row.queryId);
            const isExpanded = expandedIds.has(row.queryId);
            const hasPhotoRefs = row.referenceIds.every((id) => {
              const asset = assetMap.get(id);
              return asset !== undefined && canBeReference(asset);
            });
            const posSet = new Set(row.positiveIds);
            const negSet = new Set(row.negativeIds);
            const topKSliced = row.rankedIds.slice(0, topKCutoff);
            const hitsInK = topKSliced.filter((id) => posSet.has(id)).length;

            return (
              <div key={row.queryId}>
                {/* Summary Row */}
                <div className="flex flex-wrap items-center justify-between gap-4 px-4 py-3.5 transition-colors hover:bg-[#F6F6F8] dark:hover:bg-[#18181E]">
                  <button
                    type="button"
                    onClick={() => toggleRow(row.queryId)}
                    aria-expanded={isExpanded}
                    className="flex min-w-0 flex-1 basis-full flex-wrap items-center gap-x-3 gap-y-1 text-left sm:basis-0 sm:flex-nowrap"
                  >
                    {isExpanded ? (
                      <ChevronDown className="h-4 w-4 shrink-0 text-[#686875] dark:text-[#9CA3AF]" aria-hidden="true" />
                    ) : (
                      <ChevronRight className="h-4 w-4 shrink-0 text-[#686875] dark:text-[#9CA3AF]" aria-hidden="true" />
                    )}
                    <span className="shrink-0 font-mono text-xs font-semibold tabular-nums text-[#111114] dark:text-[#F4F4F6]">
                      {row.queryId}
                    </span>
                    <span className="shrink-0 font-mono text-[11px] uppercase text-[#686875] dark:text-[#9CA3AF]">
                      {row.protocol} · {row.group}
                    </span>
                    <span className="min-w-0 truncate text-xs text-[#4B4B57] dark:text-[#D4D4D8]">
                      {row.instruction}
                    </span>
                  </button>

                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-xs tabular-nums sm:shrink-0">
                    <span
                      className={
                        hitsInK > 0
                          ? 'text-[#15803D] dark:text-[#4ADE80]'
                          : 'text-[#B45309] dark:text-[#FBBF24]'
                      }
                    >
                      GT {hitsInK}/{row.positiveIds.length} in Top {topKCutoff}
                    </span>
                    <span className="text-[#686875] dark:text-[#9CA3AF]">MRR {row.reciprocalRank.toFixed(2)}</span>
                    {onTestInStudio && sourceQuery && !hasPhotoRefs && (
                      <span className="font-sans text-[#686875] dark:text-[#9CA3AF]">Reference has no photo</span>
                    )}
                    {onTestInStudio && sourceQuery && hasPhotoRefs && (
                      <button
                        type="button"
                        onClick={() => onTestInStudio(sourceQuery)}
                        className="font-sans font-medium text-[#9A6700] underline underline-offset-4 transition-colors hover:text-[#111114] dark:text-[#F2B705] dark:hover:text-[#F4F4F6]"
                      >
                        Try in Search
                      </button>
                    )}
                  </div>
                </div>

                {/* Expanded Visual Ground Truth + Top-K Drawer */}
                {isExpanded && (
                  <div className="space-y-6 border-t border-[#E0E0E7] bg-[#F6F6F8] p-5 dark:border-[#24242C] dark:bg-[#0D0D10]">
                    {/* Reference + Ground Truth Positives */}
                    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
                      <div className="space-y-2 lg:col-span-4">
                        <p className="text-xs font-medium text-[#4B4B57] dark:text-[#D4D4D8]">
                          Query Reference ({row.referenceIds.length})
                        </p>
                        <div className="grid grid-cols-2 gap-2.5">
                          {row.referenceIds.map((refId) => {
                            const asset = assetMap.get(refId);
                            if (!asset) return null;
                            return (
                              <button
                                key={refId}
                                type="button"
                                onClick={() => onInspectAsset?.(asset)}
                                className="overflow-hidden border border-[#D4D4DC] bg-white text-left transition-colors hover:border-[#9A6700] dark:border-[#2A2A33] dark:bg-[#131317] dark:hover:border-[#F2B705]"
                              >
                                <AssetVisual asset={asset} className="aspect-[4/3] w-full" />
                                <p className="truncate px-2 py-1 text-[11px] font-medium text-[#111114] dark:text-[#F4F4F6]">
                                  {asset.title}
                                </p>
                              </button>
                            );
                          })}
                        </div>
                      </div>

                      <div className="space-y-2 lg:col-span-8">
                        <div className="flex items-center justify-between">
                          <p className="text-xs font-medium text-[#15803D] dark:text-[#4ADE80]">
                            Ground Truth Positives ({row.positiveRanks.length})
                          </p>
                          <span className="font-mono text-[11px] text-[#686875] dark:text-[#9CA3AF]">
                            Rank among the samples
                          </span>
                        </div>
                        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4">
                          {row.positiveRanks.map(({ id, rank }) => {
                            const asset = assetMap.get(id);
                            if (!asset) return null;
                            const inTopK = rank !== null && rank <= topKCutoff;
                            return (
                              <button
                                key={id}
                                type="button"
                                onClick={() => onInspectAsset?.(asset)}
                                className={`overflow-hidden border bg-white text-left transition-colors dark:bg-[#131317] ${
                                  inTopK
                                    ? 'border-[#15803D] dark:border-[#4ADE80]/70'
                                    : 'border-[#B45309]/60 dark:border-[#FBBF24]/60'
                                }`}
                              >
                                <AssetVisual asset={asset} className="aspect-[4/3] w-full" />
                                <div className="space-y-0.5 p-2">
                                  <p className="truncate text-[11px] font-medium text-[#111114] dark:text-[#F4F4F6]">
                                    {asset.title}
                                  </p>
                                  <p
                                    className={`font-mono text-[11px] tabular-nums ${
                                      inTopK
                                        ? 'text-[#15803D] dark:text-[#4ADE80]'
                                        : 'text-[#B45309] dark:text-[#FBBF24]'
                                    }`}
                                  >
                                    {rank !== null
                                      ? `Rank #${String(rank).padStart(2, '0')} · ${inTopK ? `In Top ${topKCutoff}` : `Outside Top ${topKCutoff}`}`
                                      : 'Not ranked'}
                                  </p>
                                </div>
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    </div>

                    {/* Top-K Retrieved Strip */}
                    <div className="space-y-2 border-t border-[#E0E0E7] pt-4 dark:border-[#24242C]">
                      <div className="flex items-center justify-between">
                        <p className="text-xs font-medium text-[#111114] dark:text-[#F4F4F6]">
                          Retrieved Top {topKCutoff} Predictions
                        </p>
                        <span className="font-mono text-[11px] text-[#686875] dark:text-[#9CA3AF]">
                          GT = Ground Truth Positive · Hard Neg = Distractor
                        </span>
                      </div>
                      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
                        {topKSliced.map((predId, idx) => {
                          const asset = assetMap.get(predId);
                          if (!asset) return null;
                          const isPos = posSet.has(predId);
                          const isNeg = negSet.has(predId);
                          return (
                            <button
                              key={`${predId}-${idx}`}
                              type="button"
                              onClick={() => onInspectAsset?.(asset)}
                              className={`overflow-hidden border bg-white text-left transition-colors dark:bg-[#131317] ${
                                isPos
                                  ? 'border-[#15803D] dark:border-[#4ADE80]/80'
                                  : isNeg
                                    ? 'border-[#B45309]/70 dark:border-[#FBBF24]/70'
                                    : 'border-[#D4D4DC] hover:border-[#9A6700] dark:border-[#2A2A33] dark:hover:border-[#F2B705]'
                              }`}
                            >
                              <AssetVisual asset={asset} className="aspect-[4/3] w-full" />
                              <div className="space-y-0.5 p-2">
                                <div className="flex items-baseline justify-between gap-1 font-mono text-[11px] tabular-nums">
                                  <span className="text-[#9A6700] dark:text-[#F2B705]">#{String(idx + 1).padStart(2, '0')}</span>
                                  {isPos && <span className="font-semibold text-[#15803D] dark:text-[#4ADE80]">GT</span>}
                                  {!isPos && isNeg && <span className="font-semibold text-[#B45309] dark:text-[#FBBF24]">Hard Neg</span>}
                                </div>
                                <p className="truncate text-[11px] text-[#4B4B57] dark:text-[#D4D4D8]">{asset.title}</p>
                              </div>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
