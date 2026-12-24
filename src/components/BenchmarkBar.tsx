import { reachableTargets } from '../core/references';
import type { BenchmarkQuery, GalleryAsset, RankedMatch } from '../core/types';
import { AssetVisual } from './AssetVisual';

export type TopKChoice = 5 | 10 | 20 | 50;

interface BenchmarkBarProps {
  benchmark: BenchmarkQuery;
  matches: RankedMatch[];
  assetMap: Map<string, GalleryAsset>;
  /** Ids in the searched gallery, or null while unknown. */
  indexedIds: ReadonlySet<string> | null;
  topK: TopKChoice;
  onChangeTopK: (topK: TopKChoice) => void;
  onInspect: (asset: GalleryAsset) => void;
  onClear: () => void;
}

/** Scores one benchmark query against the live BGE-VL ranking. */
export function BenchmarkBar({
  benchmark,
  matches,
  assetMap,
  indexedIds,
  topK,
  onChangeTopK,
  onInspect,
  onClear,
}: BenchmarkBarProps) {
  const targets = new Set(reachableTargets(benchmark.positiveIds, indexedIds));
  const rankById = new Map(matches.map((match) => [match.asset.id, match.rank]));
  const ranks = Array.from(targets, (id) => rankById.get(id)).filter((rank): rank is number => rank !== undefined);
  const hits = ranks.filter((rank) => rank <= topK).length;
  const slots = Math.min(topK, matches.length);
  const good = 'text-[#15803D] dark:text-[#4ADE80]';
  const warn = 'text-[#9A4A07] dark:text-[#FBBF24]';

  return (
    <section data-testid="active-benchmark-bar" aria-label="Benchmark result" className="surface-card space-y-4 p-4">
      <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
        <p className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono tabular-nums">
          <span className="font-semibold">Benchmark {benchmark.queryId}</span>
          <span className="text-muted">{benchmark.group}</span>
          {targets.size === 0 ? (
            <span className={`font-semibold ${warn}`}>Not scored: the searched gallery does not contain these targets</span>
          ) : (
            <>
              <span className={`font-semibold ${hits > 0 ? good : warn}`}>
                {hits}/{targets.size} targets in Top {topK}
              </span>
              <span>Recall@{topK} {((hits / targets.size) * 100).toFixed(0)}%</span>
              <span>P@{topK} {(slots > 0 ? (hits / slots) * 100 : 0).toFixed(0)}%</span>
              <span>MRR {(ranks.length > 0 ? 1 / Math.min(...ranks) : 0).toFixed(2)}</span>
            </>
          )}
        </p>
        <div className="flex items-center gap-3">
          <div role="group" aria-label="Results to score" className="flex gap-1.5">
            {([5, 10, 20, 50] as const).map((choice) => (
              <button
                key={choice}
                type="button"
                aria-pressed={topK === choice}
                onClick={() => onChangeTopK(choice)}
                className={`chip ${topK === choice ? 'chip-active' : ''}`}
              >
                Top {choice}
              </button>
            ))}
          </div>
          <button type="button" onClick={onClear} className="link">
            Close
          </button>
        </div>
      </div>

      <div className="grid grid-cols-3 gap-3 border-t border-line pt-3 sm:grid-cols-5 lg:grid-cols-8">
        {Array.from(new Set(benchmark.positiveIds)).map((id) => {
          const asset = assetMap.get(id);
          if (!asset) return null;
          const rank = rankById.get(id);
          const inTopK = rank !== undefined && rank <= topK;
          return (
            <button
              key={id}
              type="button"
              onClick={() => onInspect(asset)}
              className="group overflow-hidden rounded-lg border border-line text-left hover:border-accent-ink focus-visible:outline-2 focus-visible:outline-accent"
            >
              <AssetVisual asset={asset} className="aspect-square w-full" />
              <span className={`block px-2 py-1.5 text-xs font-medium ${inTopK ? good : warn}`}>
                {rank !== undefined
                  ? `Target at #${rank}`
                  : targets.has(id)
                    ? `Not in the top ${matches.length}`
                    : 'Not in the searched gallery'}
              </span>
            </button>
          );
        })}
      </div>
    </section>
  );
}
