import type {
  FusionPolicy,
  GalleryAsset,
  RankedMatch,
  RetrievalMode,
  RetrievalRequest,
  RetrievalResponse,
} from './types';

export const EMBEDDING_DIM = 32;
export const POOLER_DIM = 64;

/** Deterministic seeded pseudo-random helper for projection weights. */
function seededValue(row: number, col: number): number {
  const x = Math.sin((row + 1) * 12.9898 + (col + 1) * 78.233) * 43758.5453;
  return x - Math.floor(x) - 0.5;
}

/**
 * Deterministic Stage 0 -> Stage 1 visual projection matrix [64 -> 32].
 * Preserves semantic primary channels (0..31) plus subtle cross-channel mixing (32..63).
 */
export function projectPooler(pooler: number[]): number[] {
  const out = new Array<number>(EMBEDDING_DIM).fill(0);
  for (let i = 0; i < EMBEDDING_DIM; i++) {
    const primary = pooler[i] ?? 0;
    let secondary = 0;
    for (let j = EMBEDDING_DIM; j < Math.min(pooler.length, POOLER_DIM); j++) {
      secondary += (pooler[j] ?? 0) * seededValue(i, j) * 0.18;
    }
    out[i] = primary + secondary;
  }
  return l2Normalize(out);
}

export function l2Normalize(vec: number[]): number[] {
  let normSq = 0;
  for (let i = 0; i < vec.length; i++) {
    normSq += vec[i] * vec[i];
  }
  const norm = Math.sqrt(normSq);
  if (norm < 1e-8) {
    return vec.map(() => 0);
  }
  return vec.map((v) => v / norm);
}

export function dotProduct(a: number[], b: number[]): number {
  const len = Math.min(a.length, b.length);
  let sum = 0;
  for (let i = 0; i < len; i++) {
    sum += a[i] * b[i];
  }
  return sum;
}

/**
 * MultiImageFusion (mirrors ml/retriever.py):
 * Fuses 1..2 projected image features before text composition and L2 normalization.
 */
export function multiImageFusion(
  imageVectors: number[][],
  textVector: number[] | null,
  mode: FusionPolicy = 'mean'
): { fused: number[]; weights: number[] } {
  if (imageVectors.length === 0) {
    throw new Error('multiImageFusion requires at least 1 reference image');
  }
  const dim = imageVectors[0].length;
  if (mode === 'mean' || imageVectors.length === 1) {
    const weights = imageVectors.map(() => 1 / imageVectors.length);
    const fused = new Array<number>(dim).fill(0);
    for (let idx = 0; idx < imageVectors.length; idx++) {
      for (let d = 0; d < dim; d++) {
        fused[d] += imageVectors[idx][d] * weights[idx];
      }
    }
    return { fused, weights };
  }

  // Attention mode: scaled dot-product between image features + positional indicators and text query.
  const guide = textVector ?? imageVectors[0];
  const scale = Math.sqrt(dim);
  const rawScores = imageVectors.map((vec, slotIdx) => {
    const indicatorBias = slotIdx === 0 ? 0.04 : -0.02;
    return dotProduct(vec, guide) / scale + indicatorBias;
  });

  const maxScore = Math.max(...rawScores);
  const exps = rawScores.map((s) => Math.exp((s - maxScore) * 4.0));
  const expSum = exps.reduce((acc, v) => acc + v, 0);
  const weights = exps.map((v) => v / expSum);

  const fused = new Array<number>(dim).fill(0);
  for (let idx = 0; idx < imageVectors.length; idx++) {
    for (let d = 0; d < dim; d++) {
      fused[d] += imageVectors[idx][d] * weights[idx];
    }
  }
  return { fused, weights };
}

/** Semantic lexicon mapping descriptive photographic terms onto the 32-dim projection space. */
const LEXICON_DIMENSIONS: Array<{ dims: number[]; weight: number; terms: string[] }> = [
  // 0..5 Environment / Subject
  { dims: [0, 18, 24], weight: 1.0, terms: ['concrete', 'pavilion', 'architecture', 'architectural', 'brutalist', 'building', 'column', 'courtyard', 'pool', 'reflecting'] },
  { dims: [1, 19, 25], weight: 1.0, terms: ['coast', 'coastal', 'sea', 'ocean', 'rock', 'basalt', 'stack', 'island', 'cliff', 'water', 'horizon'] },
  { dims: [2, 20, 26], weight: 1.0, terms: ['ceramic', 'vessel', 'pottery', 'vase', 'stoneware', 'plinth', 'travertine', 'still', 'studio', 'object', 'table'] },
  { dims: [3, 21, 27], weight: 1.0, terms: ['street', 'alley', 'urban', 'city', 'tokyo', 'kyoto', 'lantern', 'asphalt', 'pavement', 'pedestrian', 'walk'] },
  { dims: [4, 22, 27], weight: 1.0, terms: ['botanical', 'fern', 'plant', 'greenhouse', 'conservatory', 'glass', 'iron', 'foliage', 'tropical', 'garden', 'leaf', 'leaves'] },
  { dims: [5, 23, 25], weight: 1.0, terms: ['desert', 'dune', 'dunes', 'sand', 'ridge', 'arid', 'landscape', 'valley', 'horizon', 'wilderness'] },
  // 6..11 Lighting / Atmosphere
  { dims: [6, 12], weight: 0.9, terms: ['afternoon', 'sun', 'sunlight', 'diagonal', 'warmth', 'daylight', 'crisp'] },
  { dims: [7, 13, 29], weight: 0.95, terms: ['mist', 'fog', 'overcast', 'morning', 'calm', 'soft', 'diffused', 'haze', 'long exposure'] },
  { dims: [8, 12, 14], weight: 0.9, terms: ['window', 'north', 'softbox', 'velvet', 'quiet', 'indoor', 'interior'] },
  { dims: [9, 15, 30], weight: 0.95, terms: ['night', 'dusk', 'blue hour', 'evening', 'rain', 'wet', 'neon', 'glow', 'reflection', 'reflections'] },
  { dims: [10, 16], weight: 0.9, terms: ['beam', 'beams', 'sunbeam', 'sunbeams', 'midday', 'humid', 'skylight', 'bright'] },
  { dims: [11, 17], weight: 0.95, terms: ['golden', 'golden hour', 'sunset', 'sunrise', 'ochre', 'dramatic', 'twilight'] },
  // 12..17 Palette / Tone
  { dims: [12, 14], weight: 0.85, terms: ['neutral', 'stone', 'beige', 'sandstone', 'gray', 'grey', 'muted'] },
  { dims: [13, 1], weight: 0.9, terms: ['cool', 'slate', 'silver', 'blue', 'cold', 'icy'] },
  { dims: [14, 30], weight: 0.85, terms: ['dark', 'black', 'charcoal', 'matte', 'deep', 'shadow', 'shadows', 'monochrome', 'bw', 'black and white'] },
  { dims: [15, 11], weight: 0.9, terms: ['amber', 'orange', 'warm', 'lantern', 'copper', 'gold'] },
  { dims: [16, 4], weight: 0.95, terms: ['green', 'emerald', 'lush', 'moss', 'forest'] },
  { dims: [17, 5], weight: 0.95, terms: ['ochre', 'terracotta', 'earth', 'rust', 'amber'] },
  // 24..31 Composition & Optical Plates
  { dims: [24, 28], weight: 0.85, terms: ['minimal', 'minimalist', 'geometric', 'clean', 'line', 'lines', 'grid', 'symmetry'] },
  { dims: [31, 24, 14], weight: 1.0, terms: ['photogram', 'calibration', 'wedge', 'grayscale', 'diagram', 'elevation', 'blueprint', 'spectrum', 'colorimeter', 'test', 'chart'] },
];

export function tokenizeInstruction(instruction: string): string[] {
  return instruction
    .toLowerCase()
    .replace(/[^a-z0-9\s-]/g, ' ')
    .split(/\s+/)
    .filter((t) => t.length >= 2);
}

export function encodeTextInstruction(instruction: string): { vector: number[]; matchedTerms: string[] } {
  const normalized = instruction.toLowerCase();
  const tokens = tokenizeInstruction(instruction);
  const vec = new Array<number>(EMBEDDING_DIM).fill(0);
  const matchedSet = new Set<string>();

  for (const entry of LEXICON_DIMENSIONS) {
    let hits = 0;
    for (const term of entry.terms) {
      if (term.includes(' ')) {
        if (normalized.includes(term)) {
          hits += 1.4;
          matchedSet.add(term);
        }
      } else if (tokens.includes(term)) {
        hits += 1.0;
        matchedSet.add(term);
      }
    }
    if (hits > 0) {
      for (const dim of entry.dims) {
        vec[dim] += entry.weight * Math.min(2.2, hits);
      }
    }
  }

  // Subtle deterministic hash fallback for unseen vocabulary so arbitrary text always produces a unit vector
  for (const tok of tokens) {
    let h = 0;
    for (let i = 0; i < tok.length; i++) {
      h = (h * 31 + tok.charCodeAt(i)) >>> 0;
    }
    vec[h % EMBEDDING_DIM] += 0.14;
  }

  return {
    vector: l2Normalize(vec),
    matchedTerms: Array.from(matchedSet),
  };
}

export function getAssetEmbedding(asset: GalleryAsset): number[] {
  if (asset.embedding && asset.embedding.length === EMBEDDING_DIM) {
    return l2Normalize(asset.embedding);
  }
  return projectPooler(asset.poolerOutput);
}

/**
 * Encode query vector mirroring BGERetriever.encode_query:
 * - text: L2Norm(text)
 * - image: L2Norm(fused(refs))
 * - composed: L2Norm(L2Norm(fused(refs)) + L2Norm(text))
 */
export function encodeQuery(
  refAssets: GalleryAsset[],
  instruction: string,
  mode: RetrievalMode,
  fusion: FusionPolicy
): { queryVec: number[]; weights: number[]; matchedTerms: string[]; refFusedVec: number[] | null; textVec: number[] | null } {
  const hasText = mode !== 'image' && instruction.trim().length > 0;
  const { vector: textVec, matchedTerms } = hasText
    ? encodeTextInstruction(instruction)
    : { vector: null, matchedTerms: [] };

  if (mode === 'text') {
    const vec = textVec ?? new Array<number>(EMBEDDING_DIM).fill(1 / Math.sqrt(EMBEDDING_DIM));
    return { queryVec: l2Normalize(vec), weights: [], matchedTerms, refFusedVec: null, textVec: vec };
  }

  if (refAssets.length === 0) {
    throw new Error(`Mode '${mode}' requires 1 or 2 reference assets`);
  }

  const refEmbeddings = refAssets.slice(0, 2).map(getAssetEmbedding);
  const { fused, weights } = multiImageFusion(refEmbeddings, textVec, fusion);
  const normFused = l2Normalize(fused);

  if (mode === 'image' || !textVec) {
    return {
      queryVec: normFused,
      weights,
      matchedTerms,
      refFusedVec: normFused,
      textVec: null,
    };
  }

  // Composed mode (and sketch mode, whose drawing arrives as a reference image):
  // normalize each branch before summing, then re-normalize.
  const composed = normFused.map((v, idx) => v * 0.72 + textVec[idx] * 1.15);
  return {
    queryVec: l2Normalize(composed),
    weights,
    matchedTerms,
    refFusedVec: normFused,
    textVec,
  };
}

export function runRetrievalPipeline(
  gallery: GalleryAsset[],
  request: RetrievalRequest
): RetrievalResponse {
  const t0 = performance.now();
  const assetMap = new Map(gallery.map((a) => [a.id, a]));
  const refAssets = request.referenceIds
    .map((id) => assetMap.get(id))
    .filter((a): a is GalleryAsset => Boolean(a));

  const effectiveMode: RetrievalMode =
    request.mode !== 'text' && refAssets.length === 0 ? 'text' : request.mode;

  const { queryVec, weights, matchedTerms, refFusedVec, textVec } = encodeQuery(
    refAssets,
    request.instruction,
    effectiveMode,
    request.fusion
  );

  const excludeSet = request.excludeReferences ? new Set(request.referenceIds) : new Set<string>();
  const subsetSet = request.subsetIds && request.subsetIds.length > 0 ? new Set(request.subsetIds) : null;
  const instrTokens = new Set(tokenizeInstruction(request.instruction));

  const candidates: RankedMatch[] = [];
  for (const asset of gallery) {
    if (excludeSet.has(asset.id)) continue;
    if (subsetSet && !subsetSet.has(asset.id)) continue;

    const emb = getAssetEmbedding(asset);
    const stage1Score = dotProduct(queryVec, emb);
    const visualAffinity = refFusedVec ? dotProduct(refFusedVec, emb) : stage1Score;
    const textAlignment = textVec ? dotProduct(textVec, emb) : stage1Score;

    // Stage 2 fine-grained attribute + tag reranking score
    const assetTerms = new Set([
      ...asset.tags.map((t) => t.toLowerCase()),
      ...tokenizeInstruction(`${asset.title} ${asset.collection} ${asset.lighting} ${asset.palette} ${asset.medium}`),
    ]);
    let tagOverlap = 0;
    const hitTerms: string[] = [];
    for (const tok of instrTokens) {
      if (assetTerms.has(tok)) {
        tagOverlap += 1;
        hitTerms.push(tok);
      }
    }
    const denom = Math.max(1, Math.min(4, instrTokens.size));
    const lexicalBonus = instrTokens.size > 0 ? Math.min(1, tagOverlap / denom) : 0;
    const stage2Score = Math.max(-1, Math.min(1, 0.55 * textAlignment + 0.25 * visualAffinity + 0.35 * lexicalBonus));

    const alpha = request.enableRerank ? Math.max(0, Math.min(1, request.fusionAlpha)) : 0;
    const fusedScore = (1 - alpha) * stage1Score + alpha * stage2Score;

    candidates.push({
      asset,
      rank: 0,
      stage1Score,
      stage2Score,
      fusedScore,
      visualAffinity,
      textAlignment,
      matchedTerms: hitTerms.length > 0 ? hitTerms : matchedTerms.slice(0, 3),
    });
  }

  candidates.sort((a, b) => b.fusedScore - a.fusedScore || a.asset.id.localeCompare(b.asset.id));
  const topMatches = candidates.slice(0, Math.max(1, request.topK)).map((item, idx) => ({
    ...item,
    rank: idx + 1,
  }));

  const latencyMs = Math.max(0.2, performance.now() - t0);
  return {
    matches: topMatches,
    latencyMs,
    fusionWeights: weights,
    galleryCount: gallery.length,
    mode: effectiveMode,
    fusion: request.fusion,
  };
}
