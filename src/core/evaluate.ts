import type { BenchmarkQuery, EvaluationSummary, GalleryAsset } from './types';
import { runRetrievalPipeline } from './retrieval';

export interface AtKMetrics {
  recall: number;
  ap: number;
  hit: number;
}

/** Port of training/evaluate.py metrics_at_k */
export function metricsAtK(ranked: string[], positives: string[], k: number): AtKMetrics {
  const posSet = new Set(positives);
  if (posSet.size === 0) {
    throw new Error('Cannot evaluate a query without relevance labels');
  }
  let hits = 0;
  let ap = 0;
  const slice = ranked.slice(0, k);
  for (let i = 0; i < slice.length; i++) {
    if (posSet.has(slice[i])) {
      hits += 1;
      ap += hits / (i + 1);
    }
  }
  return {
    recall: hits / posSet.size,
    ap: ap / Math.min(k, posSet.size),
    hit: hits > 0 ? 1 : 0,
  };
}

/** Port of training/evaluate.py evaluate_predictions */
export function evaluatePredictions(
  predictions: Record<string, string[]>,
  queries: BenchmarkQuery[],
  ks: number[] = [1, 3, 5, 10],
  subsetPredictions?: Record<string, string[]>
): Record<string, number> {
  if (queries.length === 0) {
    throw new Error('No queries to evaluate');
  }

  const totals: Record<string, number> = {};
  for (const q of queries) {
    const ranked = predictions[q.queryId] ?? [];
    for (const k of ks) {
      const vals = metricsAtK(ranked, q.positiveIds, k);
      totals[`Recall@${k}`] = (totals[`Recall@${k}`] ?? 0) + vals.recall;
      totals[`mAP@${k}`] = (totals[`mAP@${k}`] ?? 0) + vals.ap;
      totals[`Hit@${k}`] = (totals[`Hit@${k}`] ?? 0) + vals.hit;
    }
  }

  const result: Record<string, number> = {};
  for (const [key, val] of Object.entries(totals)) {
    result[key] = val / queries.length;
  }

  if (subsetPredictions) {
    const subQueries = queries.filter((q) => q.subsetIds && q.subsetIds.length > 0);
    if (subQueries.length > 0) {
      for (const k of [1, 2, 3]) {
        const sumHits = subQueries.reduce((acc, q) => {
          const ranked = subsetPredictions[q.queryId] ?? [];
          return acc + metricsAtK(ranked, q.positiveIds, k).hit;
        }, 0);
        result[`SubsetRecall@${k}`] = sumHits / subQueries.length;
      }
      result.subset_queries = subQueries.length;
    }
  }

  result.queries = queries.length;
  return result;
}

export function runBenchmarkSuite(
  gallery: GalleryAsset[],
  queries: BenchmarkQuery[],
  options: { enableRerank: boolean; fusionAlpha: number; fusion: 'mean' | 'attention' }
): EvaluationSummary {
  const predictions: Record<string, string[]> = {};
  const subsetPredictions: Record<string, string[]> = {};
  const perQuery: EvaluationSummary['perQuery'] = [];

  for (const q of queries) {
    const res = runRetrievalPipeline(gallery, {
      referenceIds: q.referenceIds,
      instruction: q.instruction,
      mode: 'composed',
      fusion: options.fusion,
      topK: gallery.length,
      excludeReferences: true,
      enableRerank: options.enableRerank,
      fusionAlpha: options.fusionAlpha,
    });
    const rankedIds = res.matches.map((m) => m.asset.id);
    predictions[q.queryId] = rankedIds;

    if (q.subsetIds && q.subsetIds.length > 0) {
      const subRes = runRetrievalPipeline(gallery, {
        referenceIds: q.referenceIds,
        instruction: q.instruction,
        mode: 'composed',
        fusion: options.fusion,
        topK: q.subsetIds.length,
        excludeReferences: true,
        subsetIds: q.subsetIds,
        enableRerank: options.enableRerank,
        fusionAlpha: options.fusionAlpha,
      });
      subsetPredictions[q.queryId] = subRes.matches.map((m) => m.asset.id);
    }

    const posSet = new Set(q.positiveIds);
    const firstPosIdx = rankedIds.findIndex((id) => posSet.has(id));
    perQuery.push({
      queryId: q.queryId,
      protocol: q.protocol,
      instruction: q.instruction,
      referenceIds: q.referenceIds,
      positiveIds: q.positiveIds,
      topPredictions: rankedIds.slice(0, 3),
      hitAt1: firstPosIdx === 0,
      hitAt3: firstPosIdx >= 0 && firstPosIdx < 3,
      reciprocalRank: firstPosIdx >= 0 ? 1 / (firstPosIdx + 1) : 0,
    });
  }

  const metrics = evaluatePredictions(predictions, queries, [1, 3, 5, 10], subsetPredictions);
  return { metrics, perQuery };
}
