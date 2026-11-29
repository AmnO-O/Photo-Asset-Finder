import { useMemo, useState } from 'react';
import { Play } from 'lucide-react';
import type { BenchmarkQuery, FusionPolicy, GalleryAsset } from '../core/types';
import { runBenchmarkSuite } from '../core/evaluate';

interface BenchmarksViewProps {
  gallery: GalleryAsset[];
  queries: BenchmarkQuery[];
}

export function BenchmarksView({ gallery, queries }: BenchmarksViewProps) {
  const [fusion, setFusion] = useState<FusionPolicy>('attention');
  const [enableRerank, setEnableRerank] = useState(true);
  const [fusionAlpha, setFusionAlpha] = useState(0.35);
  const [runNonce, setRunNonce] = useState(0);

  const summary = useMemo(() => {
    void runNonce;
    return runBenchmarkSuite(gallery, queries, {
      enableRerank,
      fusionAlpha,
      fusion,
    });
  }, [gallery, queries, enableRerank, fusionAlpha, fusion, runNonce]);

  const assetTitleMap = useMemo(() => new Map(gallery.map((a) => [a.id, a.title])), [gallery]);

  const kpiCards = [
    { label: 'Recall@1', value: `${(summary.metrics['Recall@1'] * 100).toFixed(1)}%`, sub: 'Exact top-1 target match' },
    { label: 'Recall@3', value: `${(summary.metrics['Recall@3'] * 100).toFixed(1)}%`, sub: 'Top-3 contact sheet' },
    { label: 'mAP@5', value: summary.metrics['mAP@5'].toFixed(3), sub: 'Mean average precision' },
    {
      label: 'SubsetRecall@1',
      value: `${((summary.metrics['SubsetRecall@1'] ?? 0) * 100).toFixed(1)}%`,
      sub: `${summary.metrics.subset_queries ?? 0} subset queries`,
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
            Live evaluation harness computing Recall@K, mAP@K, Hit@K, and SubsetRecall@K across held-out single- and multi-reference queries.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-4">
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

      {/* 4-Column KPI Strip */}
      <div className="grid grid-cols-1 divide-y divide-[#E0E0E7] border border-[#E0E0E7] bg-white sm:grid-cols-2 sm:divide-x sm:divide-y-0 lg:grid-cols-4 dark:divide-[#24242C] dark:border-[#24242C] dark:bg-[#131317]">
        {kpiCards.map((kpi) => (
          <div key={kpi.label} className="p-6">
            <p className="text-xs text-[#686875] dark:text-[#9CA3AF]">{kpi.label}</p>
            <p className="mt-2 font-mono text-3xl font-semibold tabular-nums text-[#111114] dark:text-[#F4F4F6]">
              {kpi.value}
            </p>
            <p className="mt-1 text-xs text-[#7A7A88] dark:text-[#71717A]">{kpi.sub}</p>
          </div>
        ))}
      </div>

      {/* Per-Query Diagnostic Table */}
      <div className="overflow-x-auto border border-[#E0E0E7] bg-white dark:border-[#24242C] dark:bg-[#131317]">
        <table className="w-full border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-[#E0E0E7] text-[#686875] dark:border-[#24242C] dark:text-[#9CA3AF]">
              <th className="px-4 py-3 font-medium">Query ID</th>
              <th className="px-4 py-3 font-medium">Protocol</th>
              <th className="px-4 py-3 font-medium">Instruction</th>
              <th className="px-4 py-3 font-medium">Expected Target</th>
              <th className="px-4 py-3 font-medium">Top-1 Retrieved</th>
              <th className="px-4 py-3 text-right font-medium">MRR</th>
              <th className="px-4 py-3 text-right font-medium">Outcome</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#E0E0E7] dark:divide-[#24242C]">
            {summary.perQuery.map((row) => (
              <tr key={row.queryId} className="transition-colors hover:bg-[#F6F6F8] dark:hover:bg-[#18181E]">
                <td className="whitespace-nowrap px-4 py-3 font-mono tabular-nums text-[#111114] dark:text-[#F4F4F6]">
                  {row.queryId}
                </td>
                <td className="whitespace-nowrap px-4 py-3 uppercase text-[#686875] dark:text-[#9CA3AF]">
                  {row.protocol}
                </td>
                <td className="max-w-md px-4 py-3 text-[#4B4B57] dark:text-[#D4D4D8]">{row.instruction}</td>
                <td className="whitespace-nowrap px-4 py-3 text-[#4B4B57] dark:text-[#D4D4D8]">
                  {row.positiveIds.map((id) => assetTitleMap.get(id) ?? id).join(', ')}
                </td>
                <td className="whitespace-nowrap px-4 py-3 text-[#111114] dark:text-[#F4F4F6]">
                  {assetTitleMap.get(row.topPredictions[0]) ?? row.topPredictions[0]}
                </td>
                <td className="whitespace-nowrap px-4 py-3 text-right font-mono tabular-nums text-[#111114] dark:text-[#F4F4F6]">
                  {row.reciprocalRank.toFixed(3)}
                </td>
                <td className="whitespace-nowrap px-4 py-3 text-right font-mono">
                  <span
                    className={
                      row.hitAt1
                        ? 'text-[#15803D] dark:text-[#4ADE80]'
                        : 'text-[#B45309] dark:text-[#FBBF24]'
                    }
                  >
                    {row.hitAt1 ? 'Hit@1' : row.hitAt3 ? 'Hit@3' : 'Miss'}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
