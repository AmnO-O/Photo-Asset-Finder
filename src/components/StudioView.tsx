import { useRef } from 'react';
import { X, Search, SlidersHorizontal, ArrowUpRight, Upload } from 'lucide-react';
import type {
  BenchmarkQuery,
  EngineBackend,
  FusionPolicy,
  GalleryAsset,
  PresetQuery,
  RankedMatch,
  RetrievalMode,
  RetrievalResponse,
} from '../core/types';
import { computeStage1RankDeltas } from '../core/eda';
import { AssetVisual } from './AssetVisual';
import { SketchPad } from './SketchPad';

interface StudioViewProps {
  gallery: GalleryAsset[];
  presets: PresetQuery[];
  referenceIds: string[];
  instruction: string;
  mode: RetrievalMode;
  fusion: FusionPolicy;
  excludeReferences: boolean;
  enableRerank: boolean;
  fusionAlpha: number;
  subsetEnabled: boolean;
  subsetIds: string[];
  results: RetrievalResponse | null;
  isLoading: boolean;
  isUploadingRef: boolean;
  error: string | null;
  onChangeReference: (slot: 0 | 1, assetId: string | null) => void;
  onUploadReference: (file: File, targetSlot?: 0 | 1) => Promise<void>;
  onChangeInstruction: (val: string) => void;
  onChangeMode: (mode: RetrievalMode) => void;
  onChangeFusion: (fusion: FusionPolicy) => void;
  onToggleExcludeRefs: (val: boolean) => void;
  onToggleRerank: (val: boolean) => void;
  onChangeAlpha: (val: number) => void;
  onToggleSubsetEnabled: (val: boolean) => void;
  onToggleSubsetId: (assetId: string) => void;
  onApplyPreset: (preset: PresetQuery) => void;
  onRunRetrieve: () => void;
  onInspectMatch: (match: RankedMatch) => void;
  activeBenchmark?: BenchmarkQuery | null;
  onClearBenchmark?: () => void;
  topKChoice?: 5 | 10 | 20 | 'all';
  onChangeTopKChoice?: (k: 5 | 10 | 20 | 'all') => void;
  backend?: EngineBackend;
  onChangeBackend?: (backend: EngineBackend) => void;
}

export function StudioView({
  gallery,
  presets,
  referenceIds,
  instruction,
  mode,
  fusion,
  excludeReferences,
  enableRerank,
  fusionAlpha,
  subsetEnabled,
  subsetIds,
  results,
  isLoading,
  isUploadingRef,
  error,
  onChangeReference,
  onUploadReference,
  onChangeInstruction,
  onChangeMode,
  onChangeFusion,
  onToggleExcludeRefs,
  onToggleRerank,
  onChangeAlpha,
  onToggleSubsetEnabled,
  onToggleSubsetId,
  onApplyPreset,
  onRunRetrieve,
  onInspectMatch,
  activeBenchmark = null,
  onClearBenchmark,
  topKChoice = 'all',
  onChangeTopKChoice,
  backend = 'builtin',
  onChangeBackend,
}: StudioViewProps) {
  const refUploadInput0 = useRef<HTMLInputElement>(null);
  const refUploadInput1 = useRef<HTMLInputElement>(null);
  const refUploadHeaderInput = useRef<HTMLInputElement>(null);

  const assetMap = new Map(gallery.map((a) => [a.id, a]));
  const ref1 = referenceIds[0] ? assetMap.get(referenceIds[0]) ?? null : null;
  const ref2 = referenceIds[1] ? assetMap.get(referenceIds[1]) ?? null : null;

  const allMatches = results?.matches ?? [];
  const displayedMatches =
    topKChoice === 'all' ? allMatches : allMatches.slice(0, topKChoice);
  const kCutoff = topKChoice === 'all' ? allMatches.length : topKChoice;

  const rankDeltas = results ? computeStage1RankDeltas(allMatches) : new Map<string, number>();
  const fullRankById = new Map(allMatches.map((m) => [m.asset.id, m.rank]));
  const posSet = activeBenchmark ? new Set(activeBenchmark.positiveIds) : null;
  const negSet = activeBenchmark?.negativeIds ? new Set(activeBenchmark.negativeIds) : null;

  const evalSummary = (() => {
    if (!activeBenchmark || !results || !posSet) return null;
    const rankedIds = allMatches.map((m) => m.asset.id);
    const firstPosIdx = rankedIds.findIndex((id) => posSet.has(id));
    const sliceIds = displayedMatches.map((m) => m.asset.id);
    const hitsInSlice = sliceIds.filter((id) => posSet.has(id)).length;
    const uniquePosCount = Math.max(1, posSet.size);
    return {
      hitAt1: firstPosIdx === 0,
      firstRank: firstPosIdx >= 0 ? firstPosIdx + 1 : null,
      rr: firstPosIdx >= 0 ? 1 / (firstPosIdx + 1) : 0,
      hitsInSlice,
      totalPositives: posSet.size,
      recallAtK: hitsInSlice / uniquePosCount,
      precisionAtK: sliceIds.length > 0 ? hitsInSlice / sliceIds.length : 0,
    };
  })();

  const canSubmit =
    mode === 'text'
      ? instruction.trim().length > 0
      : mode === 'image' || mode === 'sketch'
        ? referenceIds.length > 0
        : referenceIds.length > 0 || instruction.trim().length > 0;

  async function handleFileSelect(e: React.ChangeEvent<HTMLInputElement>, slot?: 0 | 1) {
    const file = e.target.files?.[0];
    if (file) {
      await onUploadReference(file, slot);
    }
    e.target.value = '';
  }

  return (
    <div className="mx-auto max-w-[1440px] px-6 py-8">
      <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
        {/* Left Query Workbench Rail */}
        <aside className="surface-card animate-fade-up space-y-6 p-5 lg:col-span-4 lg:self-start">
          <div>
            <p className="micro-label">Composed image retrieval</p>
            <h1 className="mt-1.5 font-['Outfit'] text-2xl font-semibold tracking-tight text-[#111114] dark:text-[#F4F4F6]">
              Composed Retrieval Studio
            </h1>
            <p className="mt-1.5 text-sm leading-relaxed text-[#686875] dark:text-[#9CA3AF]">
              Describe the change you want, then pick one or two reference plates to search the indexed gallery.
            </p>
          </div>

          {/* Retrieval Engine Switcher */}
          <div className="space-y-2 border-t border-[#EDEDF2] pt-5 dark:border-[#22222A]">
            <span className="micro-label block">Retrieval Engine</span>
            <div
              role="tablist"
              aria-label="Retrieval engine"
              className="grid grid-cols-2 gap-1 rounded-xl border border-[#E6E6EC] bg-[#F1F1F5] p-1 dark:border-[#26262F] dark:bg-[#0A0A0C]"
            >
              {([
                { id: 'builtin', label: 'Built-in engine' },
                { id: 'huggingface', label: 'BGE-VL · HF Space' },
              ] as Array<{ id: EngineBackend; label: string }>).map((item) => {
                const active = backend === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    disabled={isLoading}
                    onClick={() => onChangeBackend?.(item.id)}
                    className={`whitespace-nowrap rounded-lg px-2 py-2 text-[11px] font-medium transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-[#F2B705] disabled:opacity-50 ${
                      active
                        ? 'bg-[#F2B705] font-semibold text-[#0A0A0C] shadow-sm'
                        : 'text-[#52525E] hover:text-[#111114] dark:text-[#9CA3AF] dark:hover:text-[#F4F4F6]'
                    }`}
                  >
                    {item.label}
                  </button>
                );
              })}
            </div>
            {backend === 'huggingface' && (
              <p className="text-[11px] leading-relaxed text-[#686875] dark:text-[#9CA3AF]">
                Runs the fine-tuned BGE-VL model on Hugging Face ZeroGPU over 37 PinPoint sample images,
                replacing the 18-asset gallery below. The first query can take longer while the model wakes up.
              </p>
            )}
          </div>

          {/* Retrieval Mode Switcher */}
          <div className="space-y-2 border-t border-[#EDEDF2] pt-5 dark:border-[#22222A]">
            <span className="micro-label block">Query Mode</span>
            <div
              role="tablist"
              aria-label="Retrieval mode"
              className="grid grid-cols-4 gap-1 rounded-xl border border-[#E6E6EC] bg-[#F1F1F5] p-1 dark:border-[#26262F] dark:bg-[#0A0A0C]"
            >
              {(['composed', 'image', 'sketch', 'text'] as RetrievalMode[]).map((item) => {
                const active = mode === item;
                return (
                  <button
                    key={item}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => onChangeMode(item)}
                    className={`whitespace-nowrap rounded-lg px-2 py-2 text-[11px] font-medium capitalize transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-[#F2B705] ${
                      active
                        ? 'bg-[#F2B705] font-semibold text-[#0A0A0C] shadow-sm'
                        : 'text-[#52525E] hover:text-[#111114] dark:text-[#9CA3AF] dark:hover:text-[#F4F4F6]'
                    }`}
                  >
                    {item}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Modification Instruction (first: say what should change, then pick the photo) */}
          {mode !== 'image' && (
            <div className="space-y-2 border-t border-[#EDEDF2] pt-5 dark:border-[#22222A]">
              <label htmlFor="instruction-input" className="block text-xs font-medium text-[#4B4B57] dark:text-[#D4D4D8]">
                {mode === 'composed'
                  ? 'Modification Instruction'
                  : mode === 'sketch'
                    ? 'Refine with text (optional)'
                    : 'Text Search Query'}
              </label>
              <textarea
                id="instruction-input"
                rows={3}
                value={instruction}
                onChange={(e) => onChangeInstruction(e.target.value)}
                placeholder="Describe lighting, subject, mood, or material shift..."
                className="field resize-none leading-relaxed"
              />
            </div>
          )}

          {/* Sketch Query Pad */}
          {mode === 'sketch' && (
            <div className="space-y-3 border-t border-[#EDEDF2] pt-5 dark:border-[#22222A]">
              <div className="flex items-center justify-between gap-2">
                <span className="micro-label">Sketch Query</span>
                {ref1 ? (
                  <button
                    type="button"
                    onClick={() => onChangeReference(0, null)}
                    className="text-[11px] font-medium text-[#686875] underline underline-offset-4 transition-colors hover:text-[#111114] dark:text-[#9CA3AF] dark:hover:text-[#F4F4F6]"
                  >
                    Remove sketch
                  </button>
                ) : (
                  <span className="micro-label">Unset</span>
                )}
              </div>

              <SketchPad isBusy={isUploadingRef} onUseSketch={(file) => onUploadReference(file, 0)} />

              <p className="text-[11px] leading-relaxed text-[#686875] dark:text-[#9CA3AF]">
                Draw a shape, silhouette or layout. Draw the colour you want too — it steers the palette. Add an
                instruction below to refine the result.
              </p>
            </div>
          )}

          {/* Reference Image Slots */}
          {mode !== 'text' && mode !== 'sketch' && (
            <div className="space-y-3 border-t border-[#EDEDF2] pt-5 dark:border-[#22222A]">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-[#4B4B57] dark:text-[#D4D4D8]">
                  Reference Frames ({referenceIds.length}/2)
                </span>
                <div className="flex items-center gap-3">
                  {referenceIds.length === 2 && results && results.fusionWeights.length === 2 && (
                    <span className="font-mono text-xs tabular-nums text-[#686875] dark:text-[#9CA3AF]">
                      {Math.round(results.fusionWeights[0] * 100)}% / {Math.round(results.fusionWeights[1] * 100)}%
                    </span>
                  )}
                  <input
                    ref={refUploadHeaderInput}
                    type="file"
                    accept="image/*"
                    onChange={(e) => void handleFileSelect(e)}
                    className="hidden"
                    aria-label="Upload reference image"
                  />
                  <button
                    type="button"
                    disabled={isUploadingRef}
                    onClick={() => refUploadHeaderInput.current?.click()}
                    className="inline-flex whitespace-nowrap items-center gap-1.5 rounded border border-[#D4D4DC] bg-[#F6F6F8] px-2.5 py-1 text-[11px] font-medium text-[#111114] transition-colors hover:border-[#9A6700] hover:text-[#9A6700] disabled:opacity-50 dark:border-[#2A2A33] dark:bg-[#0A0A0C] dark:text-[#E4E4E7] dark:hover:border-[#F2B705] dark:hover:text-[#F2B705]"
                  >
                    <Upload className="h-3 w-3" aria-hidden="true" />
                    <span>{isUploadingRef ? 'Indexing...' : 'Upload Ref'}</span>
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                {[0, 1].map((slotIdx) => {
                  const slotAsset = slotIdx === 0 ? ref1 : ref2;
                  const slotInputRef = slotIdx === 0 ? refUploadInput0 : refUploadInput1;
                  return (
                    <div key={slotIdx} className="space-y-2">
                      <input
                        ref={slotInputRef}
                        type="file"
                        accept="image/*"
                        onChange={(e) => void handleFileSelect(e, slotIdx as 0 | 1)}
                        className="hidden"
                        aria-label={`Upload image into Reference Slot ${slotIdx + 1}`}
                      />
                      <div className="relative aspect-[4/3] overflow-hidden rounded-lg border border-[#E3E3EA] bg-[#F1F1F5] dark:border-[#2A2A33] dark:bg-[#0A0A0C]">
                        {slotAsset ? (
                          <>
                            <AssetVisual asset={slotAsset} priority className="h-full w-full" />
                            <button
                              type="button"
                              onClick={() => onChangeReference(slotIdx as 0 | 1, null)}
                              aria-label={`Remove reference ${slotIdx + 1}`}
                              className="absolute top-1.5 right-1.5 flex h-7 w-7 items-center justify-center rounded-full bg-black/65 text-white backdrop-blur-sm transition-colors hover:bg-[#F2B705] hover:text-[#0A0A0C] focus-visible:outline-2 focus-visible:outline-[#F2B705]"
                            >
                              <X className="h-3.5 w-3.5" aria-hidden="true" />
                            </button>
                          </>
                        ) : (
                          <button
                            type="button"
                            disabled={isUploadingRef}
                            onClick={() => slotInputRef.current?.click()}
                            className="flex h-full w-full flex-col items-center justify-center gap-1.5 p-2 text-center text-xs text-[#686875] transition-colors hover:bg-[#E4E4EA] hover:text-[#111114] dark:text-[#71717A] dark:hover:bg-[#16161C] dark:hover:text-[#E4E4E7]"
                          >
                            <Upload className="h-4 w-4" aria-hidden="true" />
                            <span>Upload slot {slotIdx + 1}</span>
                          </button>
                        )}
                      </div>
                      <label htmlFor={`ref-select-${slotIdx}`} className="sr-only">
                        Select Reference {slotIdx + 1}
                      </label>
                      <select
                        id={`ref-select-${slotIdx}`}
                        value={slotAsset?.id ?? ''}
                        onChange={(e) => onChangeReference(slotIdx as 0 | 1, e.target.value || null)}
                        className="field !py-1.5 text-xs"
                      >
                        <option value="">None selected</option>
                        {gallery.map((asset) => (
                          <option key={asset.id} value={asset.id}>
                            {asset.title}
                          </option>
                        ))}
                      </select>
                    </div>
                  );
                })}
              </div>

              {/* Multi-Image Fusion Policy */}
              {referenceIds.length === 2 && (
                <div className="flex items-center justify-between pt-1">
                  <span className="text-xs text-[#686875] dark:text-[#9CA3AF]">Multi-Image Fusion</span>
                  <div className="flex gap-1 rounded border border-[#E0E0E7] bg-[#ECECF0] p-0.5 dark:border-[#24242C] dark:bg-[#0A0A0C]">
                    {(['mean', 'attention'] as FusionPolicy[]).map((pol) => {
                      const active = fusion === pol;
                      return (
                        <button
                          key={pol}
                          type="button"
                          onClick={() => onChangeFusion(pol)}
                          className={`whitespace-nowrap rounded px-2.5 py-1 text-xs capitalize transition-colors ${
                            active
                              ? 'bg-white text-[#111114] shadow-xs dark:bg-[#272730] dark:text-[#F4F4F6]'
                              : 'text-[#686875] hover:text-[#111114] dark:text-[#9CA3AF] dark:hover:text-[#F4F4F6]'
                          }`}
                        >
                          {pol}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Primary Retrieve Action */}
          <button
            type="button"
            disabled={!canSubmit || isLoading}
            onClick={onRunRetrieve}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-[#F2B705] px-4 py-3 text-sm font-semibold text-[#0A0A0C] shadow-[0_12px_28px_-16px_rgba(242,183,5,0.95)] transition-all duration-150 hover:bg-[#E5AC04] hover:shadow-[0_16px_34px_-16px_rgba(242,183,5,0.95)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#F2B705] active:translate-y-px disabled:cursor-not-allowed disabled:opacity-40 disabled:shadow-none dark:hover:bg-[#FACC15]"
          >
            <Search className="h-4 w-4" aria-hidden="true" />
            <span>{isLoading ? 'Retrieving...' : 'Retrieve Assets'}</span>
          </button>

          {/* Preset Queries */}
          <div className="space-y-2 border-t border-[#EDEDF2] pt-5 dark:border-[#22222A]">
            <span className="micro-label block">Quick Curated Queries</span>
            <div className="flex flex-col gap-1.5">
              {presets.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => onApplyPreset(preset)}
                  className="flex items-center justify-between gap-2 rounded-lg border border-[#E9E9EF] bg-[#FAFAFC] px-3 py-2 text-left text-xs text-[#4B4B57] transition-colors hover:border-[#D99B00] hover:bg-[#FFFBEB] hover:text-[#111114] dark:border-[#24242C] dark:bg-[#0F0F13] dark:text-[#D4D4D8] dark:hover:border-[#F2B705] dark:hover:text-[#F4F4F6]"
                >
                  <span className="truncate">{preset.label}</span>
                  <ArrowUpRight className="h-3.5 w-3.5 shrink-0 text-[#7A7A88] dark:text-[#71717A]" aria-hidden="true" />
                </button>
              ))}
            </div>
          </div>

          {/* Stage 2 Rerank & Search Controls (built-in engine only) */}
          {backend === 'builtin' && (
          <div className="space-y-4 border-t border-[#EDEDF2] pt-5 dark:border-[#22222A]">
            <div className="flex items-center gap-2 text-xs font-medium text-[#4B4B57] dark:text-[#D4D4D8]">
              <SlidersHorizontal className="h-3.5 w-3.5 text-[#686875] dark:text-[#9CA3AF]" aria-hidden="true" />
              <span>Rerank &amp; Filtering</span>
            </div>

            <label className="flex cursor-pointer items-center justify-between text-xs text-[#4B4B57] dark:text-[#D4D4D8]">
              <span>Exclude reference frames</span>
              <input
                type="checkbox"
                checked={excludeReferences}
                onChange={(e) => onToggleExcludeRefs(e.target.checked)}
                className="h-4 w-4 accent-[#D99B00] dark:accent-[#F2B705]"
              />
            </label>

            <label className="flex cursor-pointer items-center justify-between text-xs text-[#4B4B57] dark:text-[#D4D4D8]">
              <span>Stage 2 Rerank &amp; Score Fusion</span>
              <input
                type="checkbox"
                checked={enableRerank}
                onChange={(e) => onToggleRerank(e.target.checked)}
                className="h-4 w-4 accent-[#D99B00] dark:accent-[#F2B705]"
              />
            </label>

            {enableRerank && (
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-xs">
                  <label htmlFor="fusion-alpha" className="text-[#686875] dark:text-[#9CA3AF]">
                    Score Fusion Weight (α)
                  </label>
                  <span className="font-mono tabular-nums text-[#111114] dark:text-[#F4F4F6]">
                    {fusionAlpha.toFixed(2)}
                  </span>
                </div>
                <input
                  id="fusion-alpha"
                  type="range"
                  min="0"
                  max="1"
                  step="0.05"
                  value={fusionAlpha}
                  onChange={(e) => onChangeAlpha(Number(e.target.value))}
                  className="w-full accent-[#D99B00] dark:accent-[#F2B705]"
                />
              </div>
            )}

            <div className="space-y-2">
              <label className="flex cursor-pointer items-center justify-between text-xs text-[#4B4B57] dark:text-[#D4D4D8]">
                <span>Restrict to Subset Whitelist</span>
                <input
                  type="checkbox"
                  checked={subsetEnabled}
                  onChange={(e) => onToggleSubsetEnabled(e.target.checked)}
                  className="h-4 w-4 accent-[#D99B00] dark:accent-[#F2B705]"
                />
              </label>
              {subsetEnabled && (
                <div className="grid grid-cols-2 gap-1.5 pt-1">
                  {gallery.map((asset) => {
                    const checked = subsetIds.includes(asset.id);
                    return (
                      <label
                        key={asset.id}
                        className="flex cursor-pointer items-center gap-2 border border-[#E0E0E7] bg-[#F6F6F8] px-2 py-1.5 text-[11px] text-[#4B4B57] dark:border-[#24242C] dark:bg-[#0A0A0C] dark:text-[#D4D4D8]"
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => onToggleSubsetId(asset.id)}
                          className="h-3.5 w-3.5 accent-[#D99B00] dark:accent-[#F2B705]"
                        />
                        <span className="truncate">{asset.title}</span>
                      </label>
                    );
                  })}
                </div>
              )}
            </div>
          </div>
          )}
        </aside>

        {/* Right Ranked Contact Sheet */}
        <section className="space-y-6 lg:col-span-8" aria-label="Retrieval results">
          <div className="flex flex-wrap items-baseline justify-between gap-4 border-b border-[#E0E0E7] pb-4 dark:border-[#24242C]">
            <div>
              <p className="micro-label">Stage 1 → Stage 2 output</p>
              <h2 className="mt-1 font-['Outfit'] text-xl font-semibold tracking-tight text-[#111114] dark:text-[#F4F4F6]">
                Ranked Contact Sheet
              </h2>
              <p className="mt-1 text-xs text-[#686875] dark:text-[#9CA3AF]">
                {results ? (
                  <span className="font-mono tabular-nums">
                    Showing {displayedMatches.length} of {results.matches.length} candidates ({results.galleryCount} indexed) ·{' '}
                    {results.latencyMs >= 1000 ? `${(results.latencyMs / 1000).toFixed(1)} s` : `${results.latencyMs.toFixed(1)} ms`} ·{' '}
                    {results.source === 'huggingface-space' ? 'BGE-VL · HF Space · ' : ''}
                    {results.mode}
                    {results.mode !== 'text' && referenceIds.length === 2 ? ` · ${results.fusion}` : ''}
                  </span>
                ) : (
                  'Configure a query to project and rank gallery assets'
                )}
              </p>
            </div>

            {onChangeTopKChoice && (
              <div
                role="group"
                aria-label="Top-K result cutoff"
                className="flex items-center gap-1 rounded-xl border border-[#E6E6EC] bg-[#F1F1F5] p-1 dark:border-[#26262F] dark:bg-[#0A0A0C]"
              >
                {([5, 10, 20, 'all'] as const).map((choice) => {
                  const active = topKChoice === choice;
                  return (
                    <button
                      key={String(choice)}
                      type="button"
                      onClick={() => onChangeTopKChoice(choice)}
                      className={`whitespace-nowrap rounded-lg px-2.5 py-1 font-mono text-xs transition-colors ${
                        active
                          ? 'bg-[#F2B705] font-semibold text-[#0A0A0C] shadow-sm'
                          : 'text-[#686875] hover:text-[#111114] dark:text-[#9CA3AF] dark:hover:text-[#F4F4F6]'
                      }`}
                    >
                      {choice === 'all' ? 'All' : `Top ${choice}`}
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {activeBenchmark && (
            <div
              data-testid="active-benchmark-bar"
              className="surface-card space-y-4 p-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
                <div className="flex flex-wrap items-center gap-2 font-mono tabular-nums text-[#4B4B57] dark:text-[#D4D4D8]">
                  <span className="font-semibold text-[#111114] dark:text-[#F4F4F6]">
                    Evaluating {activeBenchmark.queryId}
                  </span>
                  <span aria-hidden="true">·</span>
                  <span>{activeBenchmark.group}</span>
                  {evalSummary && (
                    <>
                      <span aria-hidden="true">·</span>
                      <span
                        className={
                          evalSummary.hitsInSlice > 0
                            ? 'font-semibold text-[#15803D] dark:text-[#4ADE80]'
                            : 'font-semibold text-[#B45309] dark:text-[#FBBF24]'
                        }
                      >
                        {evalSummary.hitsInSlice}/{evalSummary.totalPositives} GT in Top {kCutoff}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span>Recall@{kCutoff} {(evalSummary.recallAtK * 100).toFixed(0)}%</span>
                      <span aria-hidden="true">·</span>
                      <span>P@{kCutoff} {(evalSummary.precisionAtK * 100).toFixed(0)}%</span>
                      <span aria-hidden="true">·</span>
                      <span>MRR {evalSummary.rr.toFixed(2)}</span>
                    </>
                  )}
                </div>
                {onClearBenchmark && (
                  <button
                    type="button"
                    onClick={onClearBenchmark}
                    className="text-xs font-medium text-[#686875] underline underline-offset-4 transition-colors hover:text-[#111114] dark:text-[#9CA3AF] dark:hover:text-[#F4F4F6]"
                  >
                    Clear evaluation
                  </button>
                )}
              </div>

              {/* Ground Truth Positives Strip */}
              <div className="space-y-2 border-t border-[#E0E0E7] pt-3 dark:border-[#24242C]">
                <p className="text-xs font-medium text-[#15803D] dark:text-[#4ADE80]">
                  Ground Truth Targets ({activeBenchmark.positiveIds.length})
                </p>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 xl:grid-cols-5">
                  {Array.from(new Set(activeBenchmark.positiveIds)).map((posId) => {
                    const posAsset = assetMap.get(posId);
                    if (!posAsset) return null;
                    const achievedRank = fullRankById.get(posId) ?? null;
                    const inTopK = achievedRank !== null && achievedRank <= kCutoff;
                    const matchObj = allMatches.find((m) => m.asset.id === posId) ?? null;
                    return (
                      <button
                        key={posId}
                        type="button"
                        onClick={() =>
                          onInspectMatch(
                            matchObj ?? {
                              asset: posAsset,
                              rank: achievedRank ?? 0,
                              stage1Score: 0,
                              stage2Score: 0,
                              fusedScore: 0,
                              visualAffinity: 0,
                              textAlignment: 0,
                              matchedTerms: [],
                            }
                          )
                        }
                        className={`overflow-hidden border bg-[#F6F6F8] text-left transition-colors dark:bg-[#0A0A0C] ${
                          inTopK
                            ? 'border-[#15803D] dark:border-[#4ADE80]/70'
                            : 'border-[#B45309]/70 dark:border-[#FBBF24]/70'
                        }`}
                      >
                        <AssetVisual asset={posAsset} className="aspect-[4/3] w-full" />
                        <div className="space-y-0.5 p-2">
                          <p className="truncate text-[11px] font-medium text-[#111114] dark:text-[#F4F4F6]">
                            {posAsset.title}
                          </p>
                          <p
                            className={`font-mono text-[10px] tabular-nums ${
                              inTopK
                                ? 'text-[#15803D] dark:text-[#4ADE80]'
                                : 'text-[#B45309] dark:text-[#FBBF24]'
                            }`}
                          >
                            {achievedRank !== null
                              ? `Rank #${String(achievedRank).padStart(2, '0')} · ${inTopK ? `In Top ${kCutoff}` : `Outside Top ${kCutoff}`}`
                              : 'Outside active filter'}
                          </p>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>
          )}

          {error && (
            <div
              role="alert"
              className="border border-[#DC2626]/40 bg-[#FEF2F2] p-4 text-sm text-[#991B1B] dark:border-[#DC2626]/50 dark:bg-[#1B1214] dark:text-[#FCA5A5]"
            >
              Retrieval failed: {error}
            </div>
          )}

          {isLoading ? (
            <div className="grid grid-cols-1 gap-6 sm:grid-cols-2 xl:grid-cols-3">
              {[1, 2, 3, 4, 5, 6].map((n) => (
                <div key={n} className="space-y-3">
                  <div className="aspect-[4/3] animate-pulse rounded-xl bg-[#E9E9EF] dark:bg-[#18181D]" />
                  <div className="h-4 w-2/3 animate-pulse rounded bg-[#E9E9EF] dark:bg-[#18181D]" />
                  <div className="h-3 w-1/2 animate-pulse rounded bg-[#E9E9EF] dark:bg-[#18181D]" />
                </div>
              ))}
            </div>
          ) : displayedMatches.length > 0 ? (
            <div
              data-testid="results-grid"
              className="grid grid-cols-1 gap-x-6 gap-y-8 sm:grid-cols-2 xl:grid-cols-3"
            >
              {displayedMatches.map((match, index) => {
                const delta = rankDeltas.get(match.asset.id) ?? 0;
                const isPositive = posSet?.has(match.asset.id) ?? false;
                const isHardNeg = negSet?.has(match.asset.id) ?? false;
                return (
                  <article
                    key={match.asset.id}
                    className="group animate-fade-up flex flex-col justify-between space-y-3"
                    style={{ animationDelay: `${Math.min(index, 12) * 35}ms` }}
                  >
                    <button
                      type="button"
                      onClick={() => onInspectMatch(match)}
                      className={`relative block w-full overflow-hidden rounded-xl border bg-white shadow-[0_1px_2px_rgba(16,16,24,0.04),0_18px_40px_-34px_rgba(16,16,24,0.6)] transition-all duration-300 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#F2B705] dark:bg-[#131317] ${
                        isPositive
                          ? 'border-[#15803D]/60 dark:border-[#4ADE80]/50'
                          : 'border-[#E3E3EA] group-hover:-translate-y-0.5 group-hover:border-[#D99B00]/70 dark:border-[#24242C] dark:group-hover:border-[#F2B705]/60'
                      }`}
                    >
                      <AssetVisual asset={match.asset} className="aspect-[4/3] w-full" />
                      <span className="absolute top-2 left-2 rounded-md bg-black/60 px-1.5 py-0.5 font-mono text-[10px] font-semibold tabular-nums text-white backdrop-blur-sm">
                        #{String(match.rank).padStart(2, '0')}
                      </span>
                      {isPositive && (
                        <span className="absolute top-2 right-2 rounded-full bg-[#15803D] px-2 py-0.5 text-[10px] font-semibold text-white">
                          GT
                        </span>
                      )}
                      <span aria-hidden="true" className="absolute inset-x-0 bottom-0 block h-0.5 bg-black/10 dark:bg-white/10">
                        <span
                          className="block h-full bg-[#D99B00] dark:bg-[#F2B705]"
                          style={{
                            width: `${Math.max(6, Math.min(100, Math.max(0, match.fusedScore) * 100))}%`,
                          }}
                        />
                      </span>
                    </button>

                    <div className="space-y-1.5">
                      <div className="flex items-baseline justify-between gap-2">
                        <h3 className="truncate text-sm font-medium text-[#111114] dark:text-[#F4F4F6]">
                          <button
                            type="button"
                            onClick={() => onInspectMatch(match)}
                            className="text-left hover:text-[#9A6700] focus-visible:outline-2 focus-visible:outline-[#F2B705] dark:hover:text-[#F2B705]"
                          >
                            {match.asset.title}
                          </button>
                        </h3>
                        <span className="shrink-0 font-mono text-xs tabular-nums text-[#9A6700] dark:text-[#F2B705]">
                          #{String(match.rank).padStart(2, '0')}
                          {delta !== 0 && (
                            <span
                              className={`ml-1.5 text-[11px] ${
                                delta > 0
                                  ? 'text-[#15803D] dark:text-[#4ADE80]'
                                  : 'text-[#B45309] dark:text-[#FBBF24]'
                              }`}
                              title="Rank movement from Stage 1 to Fused Rerank"
                            >
                              {delta > 0 ? `↑${delta}` : `↓${Math.abs(delta)}`}
                            </span>
                          )}
                        </span>
                      </div>

                      <p className="truncate text-xs text-[#686875] dark:text-[#9CA3AF]">
                        {match.asset.collection} <span aria-hidden="true">·</span> {match.asset.lighting}
                      </p>

                      {(isPositive || isHardNeg) && (
                        <p className="font-mono text-[11px] font-medium">
                          {isPositive ? (
                            <span className="text-[#15803D] dark:text-[#4ADE80]">Ground Truth: Positive</span>
                          ) : (
                            <span className="text-[#B45309] dark:text-[#FBBF24]">Ground Truth: Hard Negative</span>
                          )}
                        </p>
                      )}

                      <div className="flex items-center justify-between pt-0.5 font-mono text-[11px] tabular-nums text-[#686875] dark:text-[#A1A1AA]">
                        <span>
                          S1 {match.stage1Score.toFixed(3)} · Fused {match.fusedScore.toFixed(3)}
                        </span>
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => onChangeReference(0, match.asset.id)}
                            aria-label={`Set ${match.asset.title} as Reference 1`}
                            className="text-[#52525E] transition-colors hover:text-[#9A6700] dark:text-[#9CA3AF] dark:hover:text-[#F2B705]"
                          >
                            +Ref 1
                          </button>
                          <button
                            type="button"
                            onClick={() => onChangeReference(1, match.asset.id)}
                            aria-label={`Set ${match.asset.title} as Reference 2`}
                            className="text-[#52525E] transition-colors hover:text-[#9A6700] dark:text-[#9CA3AF] dark:hover:text-[#F2B705]"
                          >
                            +Ref 2
                          </button>
                        </div>
                      </div>
                    </div>
                  </article>
                );
              })}
            </div>
          ) : (
            <div className="rounded-2xl border border-dashed border-[#DCDCE4] bg-white/60 px-6 py-14 text-center dark:border-[#2A2A33] dark:bg-[#0F0F13]/60">
              <span className="mx-auto flex h-11 w-11 items-center justify-center rounded-full bg-[#F1F1F5] text-[#8A8A96] dark:bg-[#1A1A20] dark:text-[#71717A]">
                <Search className="h-5 w-5" aria-hidden="true" />
              </span>
              <p className="mt-4 text-sm font-medium text-[#111114] dark:text-[#F4F4F6]">No matching plates found</p>
              <p className="mx-auto mt-1 max-w-sm text-xs text-[#686875] dark:text-[#9CA3AF]">
                Adjust your subset whitelist or disable reference exclusion to expand candidate recall.
              </p>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
