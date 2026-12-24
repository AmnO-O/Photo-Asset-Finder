import { useEffect } from 'react';
import { Bookmark, ChevronLeft, ChevronRight, Download, ExternalLink, Link2, PencilLine, Plus, ScanSearch, X } from 'lucide-react';
import { canBeReference } from '../core/references';
import { isShareable } from '../core/searchUrl';
import type { GalleryAsset } from '../core/types';
import { downloadUrl, originalUrl, type PhotoActions } from '../utils/photoActions';
import { AssetVisual } from './AssetVisual';
import { Modal } from './Modal';

export interface DetailItem {
  asset: GalleryAsset;
  /** Set for search results only. */
  score?: number;
}

interface PhotoDetailProps {
  items: DetailItem[];
  index: number;
  isResult: boolean;
  /** One photo is already in the search, so a second one can join it. */
  canAddToSearch: boolean;
  actions: PhotoActions;
  onChangeIndex: (index: number) => void;
  onClose: () => void;
}

export function PhotoDetail({ items, index, isResult, canAddToSearch, actions, onChangeIndex, onClose }: PhotoDetailProps) {
  const { asset, score } = items[index];
  const hasPrevious = index > 0;
  const hasNext = index < items.length - 1;

  useEffect(() => {
    function handleKey(event: KeyboardEvent) {
      if (event.key === 'ArrowLeft' && hasPrevious) onChangeIndex(index - 1);
      if (event.key === 'ArrowRight' && hasNext) onChangeIndex(index + 1);
    }
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [index, hasPrevious, hasNext, onChangeIndex]);

  const original = originalUrl(asset);
  const download = downloadUrl(asset);
  const saved = actions.isSaved(asset);
  const facts = (
    [
      ['Type', asset.medium],
      ['Size', asset.dimensions],
      ['Lighting', asset.lighting],
      ['Colours', asset.palette],
      ['Source', asset.collection],
    ] as const
  ).filter(([, value]) => value && value !== 'Remote URL');

  function runAndClose(action: (asset: GalleryAsset) => void) {
    onClose();
    action(asset);
  }

  const arrowClass =
    'absolute top-1/2 flex h-11 w-11 -translate-y-1/2 items-center justify-center rounded-full bg-black/70 text-white hover:bg-accent hover:text-[#0A0A0C] focus-visible:outline-2 focus-visible:outline-accent disabled:invisible';

  return (
    <Modal label={asset.title} onClose={onClose} className="max-w-6xl!">
      <div className="flex max-h-[calc(100dvh-1.5rem)] flex-col overflow-y-auto lg:grid lg:grid-cols-[minmax(0,1fr)_20rem] lg:overflow-hidden">
        <div className="relative flex shrink-0 items-center justify-center bg-sunken">
          <AssetVisual key={asset.id} asset={asset} priority fit="contain" className="h-[48dvh] w-full lg:h-[min(80dvh,46rem)]" />
          {items.length > 1 && (
            <>
              <button type="button" disabled={!hasPrevious} onClick={() => onChangeIndex(index - 1)} aria-label="Previous photo" className={`${arrowClass} left-3`}>
                <ChevronLeft className="h-5 w-5" aria-hidden="true" />
              </button>
              <button type="button" disabled={!hasNext} onClick={() => onChangeIndex(index + 1)} aria-label="Next photo" className={`${arrowClass} right-3`}>
                <ChevronRight className="h-5 w-5" aria-hidden="true" />
              </button>
            </>
          )}
        </div>

        <div className="flex flex-col gap-5 p-5 lg:overflow-y-auto">
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0" aria-live="polite">
              {items.length > 1 && (
                <p className="text-xs text-muted">
                  {isResult ? 'Result' : 'Photo'} {index + 1} of {items.length}
                </p>
              )}
              <h2 className="mt-0.5 text-xl font-semibold tracking-tight">{asset.title}</h2>
              {score !== undefined && (
                <p className="mt-1 text-sm text-muted" title="Cosine similarity between your search and this photo. Compare it with other results, not with 1.">
                  Similarity <span className="font-mono tabular-nums text-ink">{score.toFixed(3)}</span>
                </p>
              )}
            </div>
            <button type="button" onClick={onClose} aria-label="Close" className="btn w-10 shrink-0 px-0!">
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>

          {canBeReference(asset) ? (
            <div className="flex flex-col gap-2">
              <button type="button" onClick={() => runAndClose(actions.onMoreLikeThis)} className="btn btn-primary">
                <ScanSearch className="h-4 w-4" aria-hidden="true" />
                More like this
              </button>
              <button type="button" onClick={() => runAndClose(actions.onDescribeChange)} className="btn">
                <PencilLine className="h-4 w-4" aria-hidden="true" />
                Describe a change
              </button>
              {canAddToSearch && (
                <button type="button" onClick={() => runAndClose(actions.onAddToSearch)} className="btn">
                  <Plus className="h-4 w-4" aria-hidden="true" />
                  Add as second photo
                </button>
              )}
            </div>
          ) : (
            <p className="text-sm text-muted">This is a drawing, not a photo, so it cannot be used in a search.</p>
          )}

          <div className="grid grid-cols-2 gap-2">
            {isShareable(asset) && (
              <button type="button" onClick={() => actions.onToggleSave(asset)} aria-pressed={saved} className="btn">
                <Bookmark className={`h-4 w-4 ${saved ? 'fill-current' : ''}`} aria-hidden="true" />
                {saved ? 'Saved' : 'Save'}
              </button>
            )}
            {download && (
              <a href={download} download={download.startsWith('/api/') ? '' : `${asset.title}.jpg`} className="btn">
                <Download className="h-4 w-4" aria-hidden="true" />
                Download
              </a>
            )}
            {original && (
              <>
                <a href={original} target="_blank" rel="noreferrer" className="btn">
                  <ExternalLink className="h-4 w-4" aria-hidden="true" />
                  Original
                </a>
                <button type="button" onClick={() => actions.onCopyLink(asset)} className="btn">
                  <Link2 className="h-4 w-4" aria-hidden="true" />
                  Copy link
                </button>
              </>
            )}
          </div>

          {facts.length > 0 && (
            <dl className="divide-y divide-line border-t border-line text-xs">
              {facts.map(([label, value]) => (
                <div key={label} className="flex justify-between gap-4 py-2">
                  <dt className="text-muted">{label}</dt>
                  <dd className="text-right">{value}</dd>
                </div>
              ))}
            </dl>
          )}
          {original && <p className="text-xs text-muted">Photos belong to their owners. Check the rights before you publish one.</p>}
        </div>
      </div>
    </Modal>
  );
}
