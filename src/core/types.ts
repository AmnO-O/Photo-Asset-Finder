export type RetrievalMode = 'composed' | 'image' | 'text';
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
  matches: RankedMatch[];
  latencyMs: number;
  fusionWeights: number[];
  galleryCount: number;
  mode: RetrievalMode;
  fusion: FusionPolicy;
}

export interface BenchmarkQuery {
  queryId: string;
  protocol: 'cirr' | 'pinpoint';
  referenceIds: string[];
  instruction: string;
  positiveIds: string[];
  subsetIds?: string[];
  group: string;
}

export interface EvaluationSummary {
  metrics: Record<string, number>;
  perQuery: Array<{
    queryId: string;
    protocol: 'cirr' | 'pinpoint';
    instruction: string;
    referenceIds: string[];
    positiveIds: string[];
    topPredictions: string[];
    hitAt1: boolean;
    hitAt3: boolean;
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
