export type RetrievalMode = 'composed' | 'image' | 'text' | 'sketch';
export type FusionPolicy = 'mean' | 'attention';
export type AssetKind = 'photo' | 'plate';

export interface GalleryAsset {
  id: string;
  title: string;
  collection: string;
  year: string;
  medium: string;
  dimensions: string;
  lighting: string;
  palette: string;
  tags: string[];
  kind: AssetKind;
  imageUrl?: string;
  plateVariant?: 'photogram' | 'step-wedge' | 'elevation' | 'colorimeter';
  /** Pre-projection Stage 0 pooler vector [64] */
  poolerOutput: number[];
  /** Optional explicit normalized embedding override */
  embedding?: number[];
  isCustom?: boolean;
}

export interface RetrievalRequest {
  referenceIds: string[];
  instruction: string;
  mode: RetrievalMode;
  fusion: FusionPolicy;
  topK: number;
  excludeReferences: boolean;
  subsetIds?: string[];
  enableRerank: boolean;
  fusionAlpha: number; // 0..1 weight for Stage 2 score
}

export interface RankedMatch {
  asset: GalleryAsset;
  rank: number;
  stage1Score: number;
  stage2Score: number;
  fusedScore: number;
  visualAffinity: number;
  textAlignment: number;
  matchedTerms: string[];
}

export interface RetrievalResponse {
  /** 'built-in' | 'external-python' | 'huggingface-space' when returned by the server */
  source?: string;
  matches: RankedMatch[];
  latencyMs: number;
  fusionWeights: number[];
  galleryCount: number;
  mode: RetrievalMode;
  fusion: FusionPolicy;
  /** What the model thinks a drawing shows, best guess first. */
  guesses?: string[];
}

export interface BenchmarkQuery {
  queryId: string;
  protocol: 'cirr' | 'pinpoint';
  referenceIds: string[];
  instruction: string;
  positiveIds: string[];
  negativeIds?: string[];
  subsetIds?: string[];
  group: string;
  category?: string;
}

export interface EvaluationSummary {
  metrics: Record<string, number>;
  perQuery: Array<{
    queryId: string;
    protocol: 'cirr' | 'pinpoint';
    group: string;
    instruction: string;
    referenceIds: string[];
    positiveIds: string[];
    negativeIds: string[];
    topPredictions: string[];
    rankedIds: string[];
    positiveRanks: Array<{ id: string; rank: number | null }>;
    negativeRanks: Array<{ id: string; rank: number | null }>;
    hitAt1: boolean;
    hitAt3: boolean;
    hitAt5: boolean;
    hitAt10: boolean;
    reciprocalRank: number;
  }>;
}

export interface PresetQuery {
  id: string;
  label: string;
  referenceIds: string[];
  instruction: string;
  mode: RetrievalMode;
  fusion: FusionPolicy;
}

export interface EmbeddingPoint2D {
  assetId: string;
  x: number; // Normalized 0..1
  y: number; // Normalized 0..1
  pc1Raw: number;
  pc2Raw: number;
}

export interface PcaProjectionResult {
  points: EmbeddingPoint2D[];
  explainedVariance: [number, number];
}

export interface DistributionBucket {
  key: string;
  label: string;
  count: number;
}

export interface EdaDatasetSummary {
  totalQueries: number;
  totalAssets: number;
  singleRefCount: number;
  multiRefCount: number;
  avgInstructionWords: number;
  groups: DistributionBucket[];
  categories: DistributionBucket[];
  wordBuckets: DistributionBucket[];
  collections: DistributionBucket[];
}
