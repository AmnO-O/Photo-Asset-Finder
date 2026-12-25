import { useMemo, useRef, useState } from 'react';
import { PencilLine, Upload, X } from 'lucide-react';
import { canBeReference } from '../core/references';
import type { GalleryAsset } from '../core/types';
import { AssetVisual } from './AssetVisual';
import { Modal } from './Modal';

export interface SpaceGallery {
  status: 'idle' | 'loading' | 'ready' | 'error';
  assets: GalleryAsset[];
}

type PickerSource = 'all' | 'samples' | 'saved' | 'yours';

const PAGE = 60;

interface PhotoPickerProps {
  space: SpaceGallery;
  samples: GalleryAsset[];
  saved: GalleryAsset[];
  uploads: GalleryAsset[];
  selectedIds: string[];
  onRetrySpace: () => void;
  onPick: (asset: GalleryAsset) => void;
  onUpload: (files: File[]) => void;
  onDraw: () => void;
  onClose: () => void;
}

export function PhotoPicker({
  space,
  samples,
  saved,
  uploads,
  selectedIds,
  onRetrySpace,
  onPick,
  onUpload,
  onDraw,
  onClose,
}: PhotoPickerProps) {
  const fileInput = useRef<HTMLInputElement>(null);
  const [source, setSource] = useState<PickerSource>('all');
  const [limit, setLimit] = useState(PAGE);

  const usableSamples = useMemo(() => samples.filter(canBeReference), [samples]);
  const sources: Array<{ id: PickerSource; label: string; assets: GalleryAsset[] }> = [
    { id: 'all', label: 'All photos', assets: space.assets },
    { id: 'samples', label: 'Samples', assets: usableSamples },
    { id: 'saved', label: 'Saved', assets: saved },
    { id: 'yours', label: 'Your photos', assets: uploads },
  ];
  const visibleSources = sources.filter((item) => item.id === 'all' || item.assets.length > 0);
  const assets = sources.find((item) => item.id === source)?.assets ?? [];

  return (
    <Modal label="Add a photo" onClose={onClose} className="max-w-5xl!">
      <div className="flex h-[min(48rem,calc(100dvh-1.5rem))] flex-col">
        <div className="space-y-4 border-b border-line p-4 md:p-5">
          <div className="flex items-start justify-between gap-3">
            <h2 className="text-xl font-semibold tracking-tight">Add a photo</h2>
            <button type="button" onClick={onClose} aria-label="Close" className="btn w-10 shrink-0 px-0!">
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
          <input
            ref={fileInput}
            type="file"
            accept="image/*"
            multiple
            aria-label="Upload a photo"
            className="hidden"
            onChange={(event) => {
              const files = Array.from(event.target.files ?? []);
              event.target.value = '';
              if (files.length > 0) onUpload(files);
            }}
          />
          <div className="grid grid-cols-2 gap-3">
            <button type="button" onClick={() => fileInput.current?.click()} className="btn min-h-14 border-dashed!">
              <Upload className="h-4 w-4" aria-hidden="true" />
              Upload<span className="hidden font-normal text-muted sm:inline">or drop, or paste</span>
            </button>
            <button type="button" onClick={onDraw} className="btn min-h-14 border-dashed!">
              <PencilLine className="h-4 w-4" aria-hidden="true" />
              Draw a sketch
            </button>
          </div>
          <div className="flex flex-wrap gap-2" role="group" aria-label="Which photos to show">
            {visibleSources.map((item) => (
              <button
                key={item.id}
                type="button"
                aria-pressed={source === item.id}
                onClick={() => {
                  setSource(item.id);
                  setLimit(PAGE);
                }}
                className={`chip ${source === item.id ? 'chip-active' : ''}`}
              >
                {item.label}
                {item.assets.length > 0 && ` (${item.assets.length.toLocaleString('en')})`}
              </button>
            ))}
          </div>
        </div>

        <div className="scroll-thin min-h-0 flex-1 overflow-y-auto p-4 md:p-5">
          {source === 'all' && space.status === 'error' ? (
            <p className="py-10 text-center text-sm text-muted">
              The photos could not be loaded.{' '}
              <button type="button" onClick={onRetrySpace} className="link">
                Try again
              </button>
            </p>
          ) : source === 'all' && space.status !== 'ready' ? (
            <p role="status" className="py-10 text-center text-sm text-muted">
              Loading photos…
            </p>
          ) : (
            <>
              <div className="grid grid-cols-3 gap-2 sm:grid-cols-5 lg:grid-cols-6">
                {assets.slice(0, limit).map((asset) => {
                  const selected = selectedIds.includes(asset.id);
                  return (
                    <button
                      key={asset.id}
                      type="button"
                      onClick={() => onPick(asset)}
                      disabled={selected}
                      aria-label={selected ? `${asset.title}, already added` : `Add ${asset.title}`}
                      className="group overflow-hidden rounded-lg border border-line hover:border-accent-ink focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:opacity-40"
                    >
                      <AssetVisual asset={asset} isSmall className="aspect-square w-full" />
                    </button>
                  );
                })}
              </div>
              {assets.length > limit && (
                <div className="mt-5 text-center">
                  <button type="button" onClick={() => setLimit((prev) => prev + PAGE)} className="btn">
                    Show more
                  </button>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </Modal>
  );
}
