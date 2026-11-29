import { useRef } from 'react';
import { X, Search, SlidersHorizontal, ArrowUpRight, Upload } from 'lucide-react';
import type {
  FusionPolicy,
  GalleryAsset,
  PresetQuery,
  RankedMatch,
  RetrievalMode,
  RetrievalResponse,
} from '../core/types';
import { AssetVisual } from './AssetVisual';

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
}: StudioViewProps) {
  const refUploadInput0 = useRef<HTMLInputElement>(null);
  const refUploadInput1 = useRef<HTMLInputElement>(null);
  const refUploadHeaderInput = useRef<HTMLInputElement>(null);

  const assetMap = new Map(gallery.map((a) => [a.id, a]));
  const ref1 = referenceIds[0] ? assetMap.get(referenceIds[0]) ?? null : null;
  const ref2 = referenceIds[1] ? assetMap.get(referenceIds[1]) ?? null : null;

  const canSubmit =
    mode === 'text'
      ? instruction.trim().length > 0
      : mode === 'image'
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
        <aside className="space-y-6 border border-[#E0E0E7] bg-white p-6 lg:col-span-4 lg:self-start dark:border-[#24242C] dark:bg-[#131317]">
          <div>
            <h1 className="font-['Outfit'] text-2xl font-semibold tracking-tight text-[#111114] dark:text-[#F4F4F6]">
              Composed Retrieval Studio
            </h1>
            <p className="mt-1.5 text-sm leading-relaxed text-[#686875] dark:text-[#9CA3AF]">
              Pair one or two reference plates with a transformation instruction to search the indexed gallery.
            </p>
          </div>

          {/* Retrieval Mode Switcher */}
          <div className="space-y-2 border-t border-[#E0E0E7] pt-5 dark:border-[#24242C]">
            <span className="block text-xs font-medium text-[#4B4B57] dark:text-[#D4D4D8]">Query Mode</span>
            <div
              role="tablist"
              aria-label="Retrieval mode"
              className="grid grid-cols-3 gap-1 rounded-md border border-[#E0E0E7] bg-[#ECECF0] p-1 dark:border-[#24242C] dark:bg-[#0A0A0C]"
            >
              {(['composed', 'image', 'text'] as RetrievalMode[]).map((item) => {
                const active = mode === item;
                return (
                  <button
                    key={item}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => onChangeMode(item)}
                    className={`whitespace-nowrap rounded px-3 py-2 text-xs font-medium capitalize transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-[#F2B705] ${
                      active
                        ? 'bg-[#F2B705] font-semibold text-[#0A0A0C]'
                        : 'text-[#52525E] hover:text-[#111114] dark:text-[#9CA3AF] dark:hover:text-[#F4F4F6]'
                    }`}
                  >
                    {item}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Reference Image Slots */}
          {mode !== 'text' && (
            <div className="space-y-3 border-t border-[#E0E0E7] pt-5 dark:border-[#24242C]">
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
                      <div className="relative aspect-[4/3] overflow-hidden border border-[#D4D4DC] bg-[#ECECF0] dark:border-[#2A2A33] dark:bg-[#0A0A0C]">
                        {slotAsset ? (
                          <>
                            <AssetVisual asset={slotAsset} priority className="h-full w-full" />
                            <button
                              type="button"
                              onClick={() => onChangeReference(slotIdx as 0 | 1, null)}
                              aria-label={`Remove reference ${slotIdx + 1}`}
                              className="absolute top-1.5 right-1.5 flex h-7 w-7 items-center justify-center bg-black/75 text-white transition-colors hover:bg-[#F2B705] hover:text-[#0A0A0C] focus-visible:outline-2 focus-visible:outline-[#F2B705]"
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
                        className="w-full border border-[#D4D4DC] bg-[#F6F6F8] px-2.5 py-2 text-xs text-[#111114] focus:border-[#D99B00] focus:outline-none dark:border-[#2A2A33] dark:bg-[#0A0A0C] dark:text-[#E4E4E7] dark:focus:border-[#F2B705]"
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

          {/* Modification Instruction */}
          {mode !== 'image' && (
            <div className="space-y-2 border-t border-[#E0E0E7] pt-5 dark:border-[#24242C]">
              <label htmlFor="instruction-input" className="block text-xs font-medium text-[#4B4B57] dark:text-[#D4D4D8]">
                {mode === 'composed' ? 'Modification Instruction' : 'Text Search Query'}
              </label>
              <textarea
                id="instruction-input"
                rows={3}
                value={instruction}
                onChange={(e) => onChangeInstruction(e.target.value)}
                placeholder="Describe lighting, subject, mood, or material shift..."
                className="w-full resize-none border border-[#D4D4DC] bg-[#F6F6F8] px-3 py-2.5 text-sm text-[#111114] placeholder:text-[#7A7A88] focus:border-[#D99B00] focus:outline-none dark:border-[#2A2A33] dark:bg-[#0A0A0C] dark:text-[#F4F4F6] dark:placeholder:text-[#71717A] dark:focus:border-[#F2B705]"
              />
            </div>
          )}

          {/* Primary Retrieve Action */}
          <button
            type="button"
            disabled={!canSubmit || isLoading}
            onClick={onRunRetrieve}
            className="flex w-full items-center justify-center gap-2 rounded-md bg-[#F2B705] px-4 py-3 text-sm font-semibold text-[#0A0A0C] transition-colors duration-150 hover:bg-[#E5AC04] disabled:cursor-not-allowed disabled:opacity-40 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#F2B705] dark:hover:bg-[#FACC15]"
          >
            <Search className="h-4 w-4" aria-hidden="true" />
            <span>{isLoading ? 'Retrieving...' : 'Retrieve Assets'}</span>
          </button>

          {/* Preset Queries */}
          <div className="space-y-2 border-t border-[#E0E0E7] pt-5 dark:border-[#24242C]">
            <span className="block text-xs font-medium text-[#686875] dark:text-[#9CA3AF]">Quick Curated Queries</span>
            <div className="flex flex-col gap-1.5">
              {presets.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => onApplyPreset(preset)}
                  className="flex items-center justify-between gap-2 border border-[#E0E0E7] bg-[#F6F6F8] px-3 py-2 text-left text-xs text-[#4B4B57] transition-colors hover:border-[#9A6700] hover:text-[#111114] dark:border-[#24242C] dark:bg-[#0A0A0C] dark:text-[#D4D4D8] dark:hover:border-[#F2B705] dark:hover:text-[#F4F4F6]"
                >
                  <span className="truncate">{preset.label}</span>
                  <ArrowUpRight className="h-3.5 w-3.5 shrink-0 text-[#7A7A88] dark:text-[#71717A]" aria-hidden="true" />
                </button>
              ))}
            </div>
          </div>

          {/* Stage 2 Rerank & Search Controls */}
          <div className="space-y-4 border-t border-[#E0E0E7] pt-5 dark:border-[#24242C]">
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
        </aside>

        {/* Right Ranked Contact Sheet */}
        <section className="space-y-6 lg:col-span-8" aria-label="Retrieval results">
          <div className="flex flex-wrap items-baseline justify-between gap-4 border-b border-[#E0E0E7] pb-4 dark:border-[#24242C]">
            <div>
              <h2 className="font-['Outfit'] text-xl font-semibold tracking-tight text-[#111114] dark:text-[#F4F4F6]">
                Ranked Contact Sheet
              </h2>
              <p className="mt-1 text-xs text-[#686875] dark:text-[#9CA3AF]">
                {results ? (
                  <span className="font-mono tabular-nums">
                    {results.matches.length} matches from {results.galleryCount} indexed plates ·{' '}
                    {results.latencyMs.toFixed(1)} ms · {results.mode}
                    {results.mode !== 'text' && referenceIds.length === 2 ? ` · ${results.fusion}` : ''}
                  </span>
                ) : (
                  'Configure a query to project and rank gallery assets'
                )}
              </p>
            </div>
          </div>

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
                  <div className="aspect-[4/3] animate-pulse bg-[#E4E4EA] dark:bg-[#18181D]" />
                  <div className="h-4 w-2/3 animate-pulse bg-[#E4E4EA] dark:bg-[#18181D]" />
                  <div className="h-3 w-1/2 animate-pulse bg-[#E4E4EA] dark:bg-[#18181D]" />
                </div>
              ))}
            </div>
          ) : results && results.matches.length > 0 ? (
            <div
              data-testid="results-grid"
              className="grid grid-cols-1 gap-x-6 gap-y-8 sm:grid-cols-2 xl:grid-cols-3"
            >
              {results.matches.map((match) => (
                <article key={match.asset.id} className="group flex flex-col justify-between space-y-3">
                  <button
                    type="button"
                    onClick={() => onInspectMatch(match)}
                    className="block w-full overflow-hidden border border-[#D4D4DC] bg-white text-left transition-colors duration-150 group-hover:border-[#9A6700] focus-visible:outline-2 focus-visible:outline-[#F2B705] dark:border-[#24242C] dark:bg-[#131317] dark:group-hover:border-[#F2B705]/70"
                  >
                    <AssetVisual asset={match.asset} className="aspect-[4/3] w-full" />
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
                      </span>
                    </div>

                    <p className="truncate text-xs text-[#686875] dark:text-[#9CA3AF]">
                      {match.asset.collection} <span aria-hidden="true">·</span> {match.asset.lighting}
                    </p>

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
              ))}
            </div>
          ) : (
            <div className="border border-[#E0E0E7] bg-white p-12 text-center dark:border-[#24242C] dark:bg-[#131317]">
              <p className="text-sm font-medium text-[#111114] dark:text-[#F4F4F6]">No matching plates found</p>
              <p className="mt-1 text-xs text-[#686875] dark:text-[#9CA3AF]">
                Adjust your subset whitelist or disable reference exclusion to expand candidate recall.
              </p>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
