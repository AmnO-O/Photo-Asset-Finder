import type {
  BenchmarkQuery,
  DistributionBucket,
  EdaDatasetSummary,
  EmbeddingPoint2D,
  GalleryAsset,
  PcaProjectionResult,
  RankedMatch,
} from './types';
import { getAssetEmbedding, tokenizeInstruction } from './retrieval';

/**
 * Deterministic 2D PCA projection over the 32-dim Stage 1 embeddings using
 * centered covariance + power iteration with orthogonal deflation.
 */
export function computePca2D(assets: GalleryAsset[]): PcaProjectionResult {
  if (assets.length === 0) {
    return { points: [], explainedVariance: [0, 0] };
  }

  const embeddings = assets.map((a) => getAssetEmbedding(a));
  const n = embeddings.length;
  const dim = embeddings[0].length;

  if (n === 1) {
    return {
      points: [{ assetId: assets[0].id, x: 0.5, y: 0.5, pc1Raw: 0, pc2Raw: 0 }],
      explainedVariance: [1, 0],
    };
  }

  const mean = new Array<number>(dim).fill(0);
  for (let i = 0; i < n; i++) {
    for (let d = 0; d < dim; d++) {
      mean[d] += embeddings[i][d] / n;
    }
  }

  const centered = embeddings.map((vec) => vec.map((v, d) => v - mean[d]));

  // Build dim x dim covariance matrix
  const cov: number[][] = Array.from({ length: dim }, () => new Array<number>(dim).fill(0));
  for (let i = 0; i < n; i++) {
    const row = centered[i];
    for (let r = 0; r < dim; r++) {
      for (let c = r; c < dim; c++) {
        cov[r][c] += (row[r] * row[c]) / n;
      }
    }
  }
  for (let r = 0; r < dim; r++) {
    for (let c = 0; c < r; c++) {
      cov[r][c] = cov[c][r];
    }
  }

  let totalVar = 0;
  for (let d = 0; d < dim; d++) {
    totalVar += cov[d][d];
  }

  const matVec = (matrix: number[][], vec: number[]): number[] => {
    const out = new Array<number>(dim).fill(0);
    for (let r = 0; r < dim; r++) {
      let s = 0;
      for (let c = 0; c < dim; c++) {
        s += matrix[r][c] * vec[c];
      }
      out[r] = s;
    }
    return out;
  };

  const normalize = (vec: number[]): number[] => {
    let sq = 0;
    for (let i = 0; i < vec.length; i++) sq += vec[i] * vec[i];
    const norm = Math.sqrt(sq);
    if (norm < 1e-10) {
      return vec.map((_, i) => (i === 0 ? 1 : 0));
    }
    return vec.map((v) => v / norm);
  };

  const powerIteration = (matrix: number[][], seedShift: number): { eigVec: number[]; eigVal: number } => {
    let v = normalize(
      Array.from({ length: dim }, (_, idx) => Math.sin((idx + 1) * (1.7 + seedShift)) + 0.5)
    );
    for (let iter = 0; iter < 40; iter++) {
      const next = matVec(matrix, v);
      let sq = 0;
      for (let i = 0; i < dim; i++) sq += next[i] * next[i];
      if (sq < 1e-12) {
        return { eigVec: v, eigVal: 0 };
      }
      v = normalize(next);
    }
    const mv = matVec(matrix, v);
    let eigVal = 0;
    for (let i = 0; i < dim; i++) eigVal += v[i] * mv[i];
    return { eigVec: v, eigVal: Math.max(0, eigVal) };
  };

  const pc1 = powerIteration(cov, 0);

  // Deflate covariance along pc1 to find orthogonal pc2
  const cov2 = cov.map((row, r) =>
    row.map((val, c) => val - pc1.eigVal * pc1.eigVec[r] * pc1.eigVec[c])
  );
  const pc2RawEig = powerIteration(cov2, 1.37);
  // Gram-Schmidt orthogonalization guard
  let proj = 0;
  for (let i = 0; i < dim; i++) proj += pc2RawEig.eigVec[i] * pc1.eigVec[i];
  const pc2Vec = normalize(pc2RawEig.eigVec.map((v, i) => v - proj * pc1.eigVec[i]));

  const rawCoords = centered.map((row, idx) => {
    let u = 0;
    let v = 0;
    for (let d = 0; d < dim; d++) {
      u += row[d] * pc1.eigVec[d];
      v += row[d] * pc2Vec[d];
    }
    return { assetId: assets[idx].id, u, v };
  });

  const minU = Math.min(...rawCoords.map((p) => p.u));
  const maxU = Math.max(...rawCoords.map((p) => p.u));
  const minV = Math.min(...rawCoords.map((p) => p.v));
  const maxV = Math.max(...rawCoords.map((p) => p.v));
  const spanU = maxU - minU;
  const spanV = maxV - minV;

  const points: EmbeddingPoint2D[] = rawCoords.map((p) => ({
    assetId: p.assetId,
    x: spanU > 1e-8 ? 0.08 + ((p.u - minU) / spanU) * 0.84 : 0.5,
    y: spanV > 1e-8 ? 0.08 + ((p.v - minV) / spanV) * 0.84 : 0.5,
    pc1Raw: p.u,
    pc2Raw: p.v,
  }));

  const safeTotal = totalVar > 1e-9 ? totalVar : 1;
  return {
    points,
    explainedVariance: [
      Math.min(1, pc1.eigVal / safeTotal),
      Math.min(1, pc2RawEig.eigVal / safeTotal),
    ],
  };
}

/**
 * Compute rank delta comparing Stage 1 pure ranking against the final fused ranking.
 * Positive delta means Stage 2 Rerank promoted the asset (e.g., #4 -> #1 gives +3).
 */
export function computeStage1RankDeltas(matches: RankedMatch[]): Map<string, number> {
  const stage1Sorted = [...matches].sort(
    (a, b) => b.stage1Score - a.stage1Score || a.asset.id.localeCompare(b.asset.id)
  );
  const stage1RankMap = new Map<string, number>();
  stage1Sorted.forEach((m, idx) => {
    stage1RankMap.set(m.asset.id, idx + 1);
  });

  const deltas = new Map<string, number>();
  for (const m of matches) {
    const s1Rank = stage1RankMap.get(m.asset.id) ?? m.rank;
    deltas.set(m.asset.id, s1Rank - m.rank);
  }
  return deltas;
}

export function getWordBucket(instruction: string): 'short' | 'medium' | 'long' {
  const count = tokenizeInstruction(instruction).length;
  if (count <= 4) return 'short';
  if (count <= 8) return 'medium';
  return 'long';
}

export function summarizeQueryDataset(
  queries: BenchmarkQuery[],
  gallery: GalleryAsset[]
): EdaDatasetSummary {
  const groupCounts = new Map<string, number>();
  const categoryCounts = new Map<string, number>();
  const collectionCounts = new Map<string, number>();
  let singleRefCount = 0;
  let multiRefCount = 0;
  let totalWords = 0;
  let shortCount = 0;
  let mediumCount = 0;
  let longCount = 0;

  for (const q of queries) {
    groupCounts.set(q.group, (groupCounts.get(q.group) ?? 0) + 1);
    const cat = q.category ?? (q.protocol === 'cirr' ? 'CIRR Benchmark' : "Women's Fashion");
    categoryCounts.set(cat, (categoryCounts.get(cat) ?? 0) + 1);

    if (q.referenceIds.length >= 2) {
      multiRefCount += 1;
    } else {
      singleRefCount += 1;
    }

    const words = tokenizeInstruction(q.instruction).length;
    totalWords += words;
    const bucket = getWordBucket(q.instruction);
    if (bucket === 'short') shortCount += 1;
    else if (bucket === 'medium') mediumCount += 1;
    else longCount += 1;
  }

  for (const asset of gallery) {
    collectionCounts.set(asset.collection, (collectionCounts.get(asset.collection) ?? 0) + 1);
  }

  const toSortedBuckets = (map: Map<string, number>): DistributionBucket[] =>
    Array.from(map.entries())
      .map(([key, count]) => ({ key, label: key, count }))
      .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));

  return {
    totalQueries: queries.length,
    totalAssets: gallery.length,
    singleRefCount,
    multiRefCount,
    avgInstructionWords: queries.length > 0 ? totalWords / queries.length : 0,
    groups: toSortedBuckets(groupCounts),
    categories: toSortedBuckets(categoryCounts),
    wordBuckets: [
      { key: 'short', label: '1–4 words', count: shortCount },
      { key: 'medium', label: '5–8 words', count: mediumCount },
      { key: 'long', label: '9+ words', count: longCount },
    ],
    collections: toSortedBuckets(collectionCounts),
  };
}

function deterministicPoolerFromId(sig: string): number[] {
  const vec = new Array<number>(64).fill(0.05);
  for (let i = 0; i < 64; i++) {
    const code = sig.charCodeAt(i % Math.max(1, sig.length));
    vec[i] = Number((((code * (i + 7)) % 100) / 250 + 0.05).toFixed(4));
  }
  return vec;
}

/**
 * Convert a PinPoint image signature (MD5-style hex) to its direct CDN URL,
 * matching training/eval_pinpoint_zeroshot.py signature_to_url() so images load
 * straight from URL with zero local downloading.
 */
export function signatureToPinUrl(sig: string): string {
  const clean = sig.trim();
  if (/^https?:\/\//i.test(clean)) return clean;
  if (clean.length < 6) return '';
  return `https://i.pinimg.com/736x/${clean.slice(0, 2)}/${clean.slice(2, 4)}/${clean.slice(4, 6)}/${clean}.jpg`;
}

export interface PinpointAttributionEntry {
  original_url?: string;
  url?: string;
  license?: string;
  author?: string;
}

interface RawPinpointImageItem {
  signature?: string;
  id?: string;
  local_file?: string;
  original_url?: string;
  url?: string;
  author?: string;
}

interface RawPinpointRow {
  query_id?: string | number;
  queryId?: string;
  instruction?: string;
  query_images?: RawPinpointImageItem[];
  positive_images_sample?: RawPinpointImageItem[];
  negative_images_sample?: RawPinpointImageItem[];
  query_image_signature?: string;
  query_image_signature2?: string;
  positive_candidates?: string[];
  negative_candidates?: string[];
  referenceIds?: string[];
  positiveIds?: string[];
  negativeIds?: string[];
  category?: string;
  query_category?: string;
  task?: string;
  group?: string;
}

/**
 * Parse PinPoint JSON annotations OR image_attribution.json maps:
 * - If given an image_attribution dictionary `{ "<sig>": { original_url, author, license } }`,
 *   returns all entries as GalleryAsset[] with direct URLs (no download required).
 * - If given query rows (nested pinpoint.py format or flat pinpoint_licensed format),
 *   resolves every image URL via row URL -> attributionMap -> signatureToPinUrl(sig).
 */
export function parsePinpointAnnotationsJson(
  raw: unknown,
  existingGallery: GalleryAsset[],
  attributionMap?: Record<string, PinpointAttributionEntry>
): { queries: BenchmarkQuery[]; newAssets: GalleryAsset[] } {
  const existingIds = new Set(existingGallery.map((a) => a.id));

  // Case 1: Dictionary / image_attribution.json map ({ "<sig>": { original_url, ... } })
  if (
    raw &&
    typeof raw === 'object' &&
    !Array.isArray(raw) &&
    !Array.isArray((raw as { queries?: unknown }).queries)
  ) {
    const dict = raw as Record<string, PinpointAttributionEntry>;
    const entries = Object.entries(dict).filter(
      ([, v]) => v && typeof v === 'object' && Boolean(v.original_url || v.url)
    );
    if (entries.length > 0) {
      const newAssets: GalleryAsset[] = [];
      for (const [sig, info] of entries) {
        if (existingIds.has(sig)) continue;
        const resolvedUrl = info.original_url || info.url || signatureToPinUrl(sig);
        newAssets.push({
          id: sig,
          title: `PinPoint ${sig.slice(0, 8)}`,
          collection: 'PinPoint Gallery',
          year: '2026',
          medium: info.license ? `Flickr ${info.license}` : 'Remote URL',
          dimensions: 'Remote URL',
          lighting: 'PinPoint Attribution',
          palette: info.author ? `by ${info.author}` : 'PinPoint Dataset',
          tags: ['pinpoint', 'url', ...(info.author ? [info.author.toLowerCase()] : [])],
          kind: 'photo',
          imageUrl: resolvedUrl,
          poolerOutput: deterministicPoolerFromId(sig),
        });
      }
      return { queries: [], newAssets };
    }
  }

  const rows: RawPinpointRow[] = Array.isArray(raw)
    ? raw
    : raw && typeof raw === 'object' && Array.isArray((raw as { queries?: unknown }).queries)
      ? ((raw as { queries: RawPinpointRow[] }).queries)
      : [];

  if (rows.length === 0) {
    throw new Error('PinPoint JSON must be a query array or an image_attribution.json URL map.');
  }

  const synthesizedMap = new Map<string, GalleryAsset>();
  const queries: BenchmarkQuery[] = [];

  const ensureAsset = (
    sig: string,
    info: { url?: string; group?: string; category?: string; author?: string; instruction?: string }
  ) => {
    if (!sig || existingIds.has(sig) || synthesizedMap.has(sig)) return;
    const attrInfo = attributionMap?.[sig];
    const resolvedUrl =
      info.url || attrInfo?.original_url || attrInfo?.url || signatureToPinUrl(sig) || undefined;
    const author = info.author || attrInfo?.author;
    const tokens = info.instruction ? tokenizeInstruction(info.instruction).slice(0, 5) : [];
    synthesizedMap.set(sig, {
      id: sig,
      title: `${info.group ?? 'PinPoint'}: ${sig.slice(0, 8)}`,
      collection: info.category ? `PinPoint - ${info.category}` : 'PinPoint Dataset',
      year: '2026',
      medium: attrInfo?.original_url ? 'Flickr CC URL' : 'Remote CDN URL',
      dimensions: 'Remote URL',
      lighting: info.group ?? 'PinPoint',
      palette: author ? `by ${author}` : 'PinPoint URL',
      tags: ['pinpoint', ...(info.group ? [info.group.toLowerCase()] : []), ...tokens],
      kind: 'photo',
      imageUrl: resolvedUrl,
      poolerOutput: deterministicPoolerFromId(sig),
    });
  };

  rows.forEach((row, idx) => {
    const rawId = row.queryId ?? row.query_id ?? idx + 1;
    const queryId =
      typeof rawId === 'string' && rawId.startsWith('query_')
        ? rawId
        : `query_${String(rawId).replace(/^query_/, '').padStart(5, '0')}`;
    const instruction = String(row.instruction ?? '').trim();
    if (!instruction) return;

    const group =
      String(row.group ?? row.task ?? row.query_category ?? row.category ?? 'PinPoint').trim() || 'PinPoint';
    const category = row.category ? String(row.category) : row.query_category ? String(row.query_category) : "Women's Fashion";

    let referenceIds: string[] = [];
    let positiveIds: string[] = [];
    let negativeIds: string[] = [];

    if (Array.isArray(row.query_images)) {
      for (const item of row.query_images) {
        const sig = String(item.signature ?? item.id ?? '');
        if (!sig) continue;
        referenceIds.push(sig);
        ensureAsset(sig, {
          url: item.original_url ?? item.url,
          group,
          category,
          author: item.author,
          instruction,
        });
      }
      for (const item of row.positive_images_sample ?? []) {
        const sig = String(item.signature ?? item.id ?? '');
        if (!sig) continue;
        positiveIds.push(sig);
        ensureAsset(sig, {
          url: item.original_url ?? item.url,
          group,
          category,
          author: item.author,
          instruction,
        });
      }
      for (const item of row.negative_images_sample ?? []) {
        const sig = String(item.signature ?? item.id ?? '');
        if (!sig) continue;
        negativeIds.push(sig);
        ensureAsset(sig, {
          url: item.original_url ?? item.url,
          group,
          category,
          author: item.author,
        });
      }
    } else {
      const refs = [
        ...(row.referenceIds ?? []),
        ...(row.query_image_signature ? [row.query_image_signature] : []),
        ...(row.query_image_signature2 ? [row.query_image_signature2] : []),
      ]
        .map((s) => String(s))
        .filter((s) => s && s !== 'nan' && s !== 'None');
      referenceIds = Array.from(new Set(refs));

      positiveIds = Array.from(
        new Set([...(row.positiveIds ?? []), ...(row.positive_candidates ?? [])].map(String).filter(Boolean))
      );
      negativeIds = Array.from(
        new Set([...(row.negativeIds ?? []), ...(row.negative_candidates ?? [])].map(String).filter(Boolean))
      );

      for (const sig of [...referenceIds, ...positiveIds, ...negativeIds]) {
        ensureAsset(sig, { group, category, instruction });
      }
    }

    positiveIds = Array.from(new Set(positiveIds));
    negativeIds = Array.from(new Set(negativeIds));
    if (referenceIds.length === 0 || positiveIds.length === 0) return;

    const subsetIds = Array.from(new Set([...referenceIds, ...positiveIds, ...negativeIds]));

    queries.push({
      queryId,
      protocol: 'pinpoint',
      referenceIds,
      instruction,
      positiveIds,
      negativeIds: negativeIds.length > 0 ? negativeIds : undefined,
      subsetIds,
      group,
      category,
    });
  });

  if (queries.length === 0) {
    throw new Error('No valid PinPoint queries (with reference IDs, instruction, and positives) found.');
  }

  return {
    queries,
    newAssets: Array.from(synthesizedMap.values()),
  };
}
