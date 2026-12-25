import type { ReactNode } from 'react';
import { Bookmark, ExternalLink, ScanSearch } from 'lucide-react';
import { canBeReference } from '../core/references';
import { isShareable } from '../core/searchUrl';
import type { GalleryAsset } from '../core/types';
import { originalUrl, type PhotoActions } from '../utils/photoActions';
import { AssetVisual } from './AssetVisual';

interface PhotoCardProps {
  asset: GalleryAsset;
  actions: PhotoActions;
  onOpen: () => void;
  rank?: number;
  /** Short marker on the image, for example a benchmark role. */
  badge?: string;
  showTitle?: boolean;
  extraAction?: ReactNode;
}

export function PhotoCard({ asset, actions, onOpen, rank, badge, showTitle = false, extraAction }: PhotoCardProps) {
  const name = rank ? `Result ${rank}, ${asset.title}` : asset.title;
  const original = originalUrl(asset);
  const saved = actions.isSaved(asset);

  return (
    <article className="group min-w-0">
      <div className="relative">
        <button
          type="button"
          onClick={onOpen}
          aria-label={`View ${name}`}
          className="block w-full overflow-hidden rounded-xl border border-line bg-surface transition-colors group-hover:border-accent-ink focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
        >
          <AssetVisual asset={asset} isSmall className="aspect-square w-full" />
        </button>
        {rank && (
          <span className="pointer-events-none absolute top-2 left-2 rounded-md bg-black/70 px-1.5 py-0.5 text-xs font-semibold tabular-nums text-white">
            {rank}
          </span>
        )}
        {badge && (
          <span className="pointer-events-none absolute top-2 right-2 rounded-md bg-[#15803D] px-1.5 py-0.5 text-xs font-semibold text-white">
            {badge}
          </span>
        )}
        <div className="photo-actions">
          {canBeReference(asset) && (
            <button
              type="button"
              onClick={() => actions.onMoreLikeThis(asset)}
              aria-label={`More like this: ${name}`}
              className="photo-action min-w-0 flex-1 px-1.5"
            >
              <ScanSearch className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span className="sm:hidden">Similar</span>
              <span className="hidden sm:inline">More like this</span>
            </button>
          )}
          {isShareable(asset) && (
            <button
              type="button"
              onClick={() => actions.onToggleSave(asset)}
              aria-pressed={saved}
              aria-label={`Save ${name}`}
              title={saved ? 'Remove from saved' : 'Save'}
              className="photo-action shrink-0"
            >
              <Bookmark className={`h-4 w-4 ${saved ? 'fill-current' : ''}`} aria-hidden="true" />
            </button>
          )}
          {original && (
            <a
              href={original}
              target="_blank"
              rel="noreferrer"
              aria-label={`Open the original of ${name} in a new tab`}
              title="Open original"
              className="photo-action shrink-0"
            >
              <ExternalLink className="h-4 w-4" aria-hidden="true" />
            </a>
          )}
          {extraAction}
        </div>
      </div>
      {showTitle && <p className="mt-2 truncate text-sm font-medium">{asset.title}</p>}
    </article>
  );
}
