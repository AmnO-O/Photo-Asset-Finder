import { useState, type RefObject } from 'react';
import { ImagePlus, Loader2, PencilLine, Search, Sparkles, X } from 'lucide-react';
import { MAX_REFERENCES, modeForQuery } from '../core/references';
import { textForSketch } from '../core/sketch';
import type { GalleryAsset } from '../core/types';
import { isSketchOnly, SKETCH_COLLECTION } from '../utils/photoActions';
import { AssetVisual } from './AssetVisual';

const CHANGE_IDEAS = ['in deep navy', 'at night', 'in heavy rain'];
const SCENE_IDEAS = ['foggy coast at dawn', 'floral summer dress', 'neon street after rain'];

export interface SearchComposerProps {
  references: GalleryAsset[];
  instruction: string;
  isLoading: boolean;
  isAddingPhoto: boolean;
  notice: string | null;
  textRef: RefObject<HTMLTextAreaElement | null>;
  onChangeInstruction: (value: string) => void;
  onAddPhoto: () => void;
  onRemovePhoto: (assetId: string) => void;
  onEditSketch: (asset: GalleryAsset) => void;
  onSearch: () => void;
  onCancel: () => void;
  onClear: () => void;
  onImproveQuery: (instruction: string) => Promise<string>;
}

export function SearchComposer({
  references,
  instruction,
  isLoading,
  isAddingPhoto,
  notice,
  textRef,
  onChangeInstruction,
  onAddPhoto,
  onRemovePhoto,
  onEditSketch,
  onSearch,
  onCancel,
  onClear,
  onImproveQuery,
}: SearchComposerProps) {
  const [isImproving, setIsImproving] = useState(false);
  const [improveError, setImproveError] = useState<string | null>(null);
  const [improved, setImproved] = useState<{ before: string; after: string } | null>(null);

  const hasPhoto = references.length > 0;
  const fromSketch = isSketchOnly(references);
  const hasText = instruction.trim().length > 0;
  const canSearch = modeForQuery(references.length, instruction) !== null && !isAddingPhoto;
  const ideas = hasPhoto ? CHANGE_IDEAS : SCENE_IDEAS;
  // The undo note belongs to the rewritten text only, not to later edits.
  const showUndo = improved !== null && improved.after === instruction;

  async function handleImprove() {
    setIsImproving(true);
    setImproveError(null);
    try {
      const after = await onImproveQuery(instruction);
      setImproved({ before: instruction, after });
      onChangeInstruction(after);
    } catch (err) {
      setImproveError(err instanceof Error ? err.message : 'Could not improve the text. Try again.');
    } finally {
      setIsImproving(false);
    }
  }

  return (
    <form
      aria-label="Photo search"
      className="surface-card p-4 md:p-5"
      onSubmit={(event) => {
        event.preventDefault();
        if (!canSearch || isLoading) return;
        // Close the phone keyboard so the results are visible.
        if (window.matchMedia('(hover: none)').matches) textRef.current?.blur();
        onSearch();
      }}
    >
      <div className="flex flex-col gap-4 md:flex-row">
        <div className="flex shrink-0 gap-3">
          {Array.from({ length: MAX_REFERENCES }, (_, slot) => {
            const asset = references[slot];
            if (!asset) {
              return (
                <button
                  key={slot}
                  type="button"
                  onClick={onAddPhoto}
                  disabled={isAddingPhoto}
                  className={`flex h-28 flex-1 flex-col items-center justify-center gap-1.5 rounded-xl border border-dashed border-muted/60 px-2 text-center text-xs font-medium hover:border-accent-ink hover:bg-sunken focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent md:h-32 md:w-32 md:flex-none ${
                    slot === references.length ? 'text-ink' : 'text-muted'
                  }`}
                >
                  <ImagePlus className="h-5 w-5" aria-hidden="true" />
                  {slot === 0 ? 'Add a photo' : 'Second photo'}
                  {slot > 0 && <span className="font-normal text-muted">optional</span>}
                </button>
              );
            }
            return (
              <div key={asset.id} className="relative h-28 flex-1 overflow-hidden rounded-xl border border-line md:h-32 md:w-32 md:flex-none">
                <AssetVisual asset={asset} priority className="h-full w-full" />
                <button
                  type="button"
                  onClick={() => onRemovePhoto(asset.id)}
                  aria-label={`Remove ${asset.title}`}
                  className="absolute top-1.5 right-1.5 flex h-8 w-8 items-center justify-center rounded-full bg-black/70 text-white hover:bg-accent hover:text-[#0A0A0C] focus-visible:outline-2 focus-visible:outline-accent"
                >
                  <X className="h-4 w-4" aria-hidden="true" />
                </button>
                {asset.collection === SKETCH_COLLECTION && (
                  <button
                    type="button"
                    onClick={() => onEditSketch(asset)}
                    className="absolute inset-x-1.5 bottom-1.5 flex h-8 items-center justify-center gap-1.5 rounded-lg bg-black/70 text-xs font-semibold text-white hover:bg-accent hover:text-[#0A0A0C] focus-visible:outline-2 focus-visible:outline-accent"
                  >
                    <PencilLine className="h-3.5 w-3.5" aria-hidden="true" />
                    Edit
                  </button>
                )}
              </div>
            );
          })}
        </div>

        <div className="min-w-0 flex-1">
          <div className="mb-1.5 flex min-h-7 items-center justify-between gap-2">
            <label htmlFor="search-text" className="text-sm font-semibold">
              {fromSketch ? 'What is it?' : hasPhoto ? 'What should change?' : 'Describe the photo'}
              {hasPhoto && !fromSketch && <span className="hidden font-normal text-muted sm:inline"> (optional)</span>}
            </label>
            {hasText && (
              <button
                type="button"
                onClick={() => void handleImprove()}
                disabled={isImproving}
                title="Let an AI helper rewrite your text into a clearer sentence"
                className="inline-flex shrink-0 items-center gap-1.5 rounded-md px-1.5 py-1 text-xs whitespace-nowrap font-semibold text-accent-ink hover:underline focus-visible:outline-2 focus-visible:outline-accent disabled:opacity-60"
              >
                <Sparkles className={`h-3.5 w-3.5 ${isImproving ? 'animate-pulse' : ''}`} aria-hidden="true" />
                {isImproving ? 'Improving…' : 'Improve text'}
              </button>
            )}
          </div>
          <textarea
            id="search-text"
            ref={textRef}
            rows={2}
            maxLength={600}
            enterKeyHint="search"
            value={instruction}
            onChange={(event) => {
              onChangeInstruction(event.target.value);
              setImproveError(null);
            }}
            onKeyDown={(event) => {
              // Enter searches; Shift+Enter adds a line. Skip while an input method is composing.
              if (event.key !== 'Enter' || event.shiftKey || event.nativeEvent.isComposing) return;
              event.preventDefault();
              event.currentTarget.form?.requestSubmit();
            }}
            placeholder={
              fromSketch
                ? 'For example: a red summer dress'
                : hasPhoto
                  ? 'For example: the same dress in deep navy'
                  : 'For example: a wet street with neon lights at night'
            }
            className="field resize-none text-base! leading-relaxed md:text-sm!"
          />
          {improveError && (
            <p role="alert" className="mt-1.5 text-xs text-[#B42318] dark:text-[#FCA5A5]">
              {improveError}
            </p>
          )}
          {showUndo ? (
            <p role="status" className="mt-2 text-xs text-muted">
              Text rewritten by the AI helper.{' '}
              <button
                type="button"
                onClick={() => {
                  onChangeInstruction(improved.before);
                  setImproved(null);
                }}
                className="link"
              >
                Undo
              </button>
            </p>
          ) : fromSketch ? (
            (!hasText || textForSketch(instruction) !== instruction.trim()) && (
              <p className="mt-2 text-xs text-muted">
                {hasText
                  ? 'We add “a photo of” before your words, so the search looks for photos and not drawings.'
                  : 'A drawing alone mostly finds other drawings. Say what it is to find real photos.'}
              </p>
            )
          ) : (
            !hasText && (
              <div className="mt-2 flex flex-wrap items-center gap-2">
                <span className="text-xs text-muted">Try</span>
                {ideas.map((idea) => (
                  <button
                    key={idea}
                    type="button"
                    onClick={() => {
                      onChangeInstruction(idea);
                      textRef.current?.focus();
                    }}
                    className="chip"
                  >
                    {idea}
                  </button>
                ))}
              </div>
            )
          )}
        </div>

        <div className="flex shrink-0 flex-col gap-2 md:w-36 md:pt-8.5">
          <button
            type="submit"
            disabled={!canSearch || isLoading}
            aria-describedby={canSearch ? undefined : 'search-hint'}
            className="btn btn-primary min-h-12 text-base! md:text-sm!"
          >
            {isLoading ? (
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            ) : (
              <Search className="h-4 w-4" aria-hidden="true" />
            )}
            {isLoading ? 'Searching…' : 'Search'}
          </button>
          {isLoading ? (
            <button type="button" onClick={onCancel} className="btn">
              Cancel
            </button>
          ) : (
            (hasPhoto || hasText) && (
              <button type="button" onClick={onClear} className="link self-center py-1.5 text-xs">
                Start over
              </button>
            )
          )}
        </div>
      </div>

      <p id="search-hint" className={`mt-3 text-xs text-muted ${canSearch ? 'hidden sm:block' : ''}`}>
        {isAddingPhoto
          ? 'Adding your photo…'
          : canSearch
            ? 'You can drop or paste a photo anywhere on this page.'
            : 'Add a photo or type a description to search. You can also drop or paste a photo here.'}
      </p>
      {notice && (
        <p role="status" className="mt-2 rounded-lg bg-sunken px-3 py-2 text-sm">
          {notice}
        </p>
      )}
    </form>
  );
}
