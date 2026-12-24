import { useMemo, useRef, useState } from 'react';
import { ImagePlus, Trash2 } from 'lucide-react';
import { parsePinpointAnnotationsJson } from '../core/eda';
import type { GalleryAsset } from '../core/types';
import type { PhotoActions } from '../utils/photoActions';
import { PhotoCard } from './PhotoCard';
import type { SpaceGallery } from './PhotoPicker';

export type BrowseSource = 'all' | 'samples' | 'yours' | 'saved';

const PAGE = 60;

interface BrowseViewProps {
  source: BrowseSource;
  onChangeSource: (source: BrowseSource) => void;
  space: SpaceGallery;
  samples: GalleryAsset[];
  uploads: GalleryAsset[];
  saved: GalleryAsset[];
  actions: PhotoActions;
  onRetrySpace: () => void;
  onAddPhotos: (files: File[]) => void;
  onAddAssets: (assets: GalleryAsset[]) => void;
  onRemoveUpload: (assetId: string) => void;
  onInspect: (assets: GalleryAsset[], index: number) => void;
}

/** Loads PinPoint image links into the samples. Kept for dataset work, away from everyday use. */
function DatasetTools({ samples, onAddAssets }: { samples: GalleryAsset[]; onAddAssets: (assets: GalleryAsset[]) => void }) {
  const jsonInput = useRef<HTMLInputElement>(null);
  const [offset, setOffset] = useState(0);
  const [hasMore, setHasMore] = useState(true);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);

  async function loadFromServer(all: boolean) {
    setBusy(true);
    setMessage(null);
    try {
      const res = await fetch(`/api/pinpoint-assets?offset=${offset}&${all ? 'all=true' : 'limit=24'}`);
      if (!res.ok) throw new Error(`The server answered with an error (${res.status}).`);
      const data = (await res.json()) as { assets: GalleryAsset[]; total: number; hasMore: boolean };
      const known = new Set(samples.map((asset) => asset.id));
      const fresh = data.assets.filter((asset) => !known.has(asset.id));
      if (fresh.length > 0) onAddAssets(fresh);
      setOffset((prev) => prev + data.assets.length);
      setHasMore(data.hasMore);
      setMessage(data.total === 0 ? 'This server has no local PinPoint files.' : `Added ${fresh.length} photos.`);
    } catch (err) {
      setMessage(err instanceof Error ? err.message : 'Could not load the photos.');
    } finally {
      setBusy(false);
    }
  }

  async function loadFromFile(file: File) {
    try {
      const parsed = parsePinpointAnnotationsJson(JSON.parse(await file.text()) as unknown, samples);
      if (parsed.newAssets.length > 0) onAddAssets(parsed.newAssets);
      setMessage(`Added ${parsed.newAssets.length} photos from ${file.name}.`);
    } catch {
      setMessage(`${file.name} is not a PinPoint JSON file.`);
    }
  }

  return (
    <details className="rounded-xl border border-line px-4 py-3 text-sm">
      <summary className="cursor-pointer font-medium">Dataset tools</summary>
      <p className="mt-2 text-muted">Add PinPoint image links to the samples. This does not change which photos are searched.</p>
      <div className="mt-3 flex flex-wrap gap-2">
        <input
          ref={jsonInput}
          type="file"
          accept=".json,application/json"
          aria-label="PinPoint JSON file"
          className="hidden"
          onChange={(event) => {
            const file = event.target.files?.[0];
            event.target.value = '';
            if (file) void loadFromFile(file);
          }}
        />
        <button type="button" onClick={() => jsonInput.current?.click()} className="btn">
          Open PinPoint JSON
        </button>
        <button type="button" disabled={busy || !hasMore} onClick={() => void loadFromServer(false)} className="btn">
          Load 24 from server
        </button>
        <button type="button" disabled={busy || !hasMore} onClick={() => void loadFromServer(true)} className="btn">
          Load all from server
        </button>
      </div>
      {message && (
        <p role="status" className="mt-2 text-muted">
          {message}
        </p>
      )}
    </details>
  );
}

export function BrowseView({
  source,
  onChangeSource,
  space,
  samples,
  uploads,
  saved,
  actions,
  onRetrySpace,
  onAddPhotos,
  onAddAssets,
  onRemoveUpload,
  onInspect,
}: BrowseViewProps) {
  const fileInput = useRef<HTMLInputElement>(null);
  const [filter, setFilter] = useState('');
  const [limit, setLimit] = useState(PAGE);

  const filteredSamples = useMemo(() => {
    const words = filter.trim().toLowerCase();
    if (!words) return samples;
    return samples.filter((asset) =>
      `${asset.title} ${asset.collection} ${asset.lighting} ${asset.palette} ${asset.tags.join(' ')}`.toLowerCase().includes(words)
    );
  }, [samples, filter]);

  const sources: Array<{ id: BrowseSource; label: string; count: number }> = [
    { id: 'all', label: 'All photos', count: space.assets.length },
    { id: 'samples', label: 'Samples', count: samples.length },
    { id: 'yours', label: 'Your photos', count: uploads.length },
    { id: 'saved', label: 'Saved', count: saved.length },
  ];
  const assets = { all: space.assets, samples: filteredSamples, yours: uploads, saved }[source];
  const help = {
    all: 'These are the photos every search looks through.',
    samples: 'Extra photos to start a search from. Searches do not return most of them.',
    yours: 'Photos you added in this tab. You can search with them, but they are never part of the results.',
    saved: 'Saved in this browser only.',
  }[source];
  const emptyText = {
    all: 'No photos to show.',
    samples: 'No sample matches this filter.',
    yours: 'You have not added a photo yet.',
    saved: 'Nothing saved yet. Use the bookmark on any photo.',
  }[source];

  return (
    <div className="mx-auto max-w-[1440px] space-y-6 px-4 py-6 md:px-6 md:py-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight md:text-3xl">Browse photos</h1>
          <p className="mt-1 text-sm text-muted">{help}</p>
        </div>
        <input
          ref={fileInput}
          type="file"
          accept="image/*"
          multiple
          aria-label="Add reference photo"
          className="hidden"
          onChange={(event) => {
            const files = Array.from(event.target.files ?? []);
            event.target.value = '';
            if (files.length > 0) onAddPhotos(files);
          }}
        />
        <button type="button" onClick={() => fileInput.current?.click()} className="btn">
          <ImagePlus className="h-4 w-4" aria-hidden="true" />
          Add reference photo
        </button>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap gap-2" role="group" aria-label="Which photos to show">
          {sources.map((item) => (
            <button
              key={item.id}
              type="button"
              aria-pressed={source === item.id}
              onClick={() => {
                onChangeSource(item.id);
                setLimit(PAGE);
              }}
              className={`chip py-1.5! text-xs! ${source === item.id ? 'chip-active' : ''}`}
            >
              {item.label}
              {item.count > 0 && ` (${item.count.toLocaleString('en')})`}
            </button>
          ))}
        </div>
        {source === 'samples' && (
          <input
            type="search"
            value={filter}
            onChange={(event) => setFilter(event.target.value)}
            placeholder="Filter by title or tag"
            aria-label="Filter samples"
            className="field sm:w-64!"
          />
        )}
      </div>

      {source === 'all' && space.status === 'error' ? (
        <p role="alert" className="py-14 text-center text-sm text-muted">
          The photos could not be loaded.{' '}
          <button type="button" onClick={onRetrySpace} className="link">
            Try again
          </button>
        </p>
      ) : source === 'all' && space.status !== 'ready' ? (
        <p role="status" className="py-14 text-center text-sm text-muted">
          Loading photos…
        </p>
      ) : assets.length === 0 ? (
        <p className="rounded-2xl border border-dashed border-line py-14 text-center text-sm text-muted">{emptyText}</p>
      ) : (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:gap-4 lg:grid-cols-4 xl:grid-cols-5">
          {assets.slice(0, limit).map((asset, index) => (
            <PhotoCard
              key={asset.id}
              asset={asset}
              actions={actions}
              showTitle={source === 'samples' || source === 'yours'}
              onOpen={() => onInspect(assets, index)}
              extraAction={
                source === 'yours' && (
                  <button
                    type="button"
                    onClick={() => onRemoveUpload(asset.id)}
                    aria-label={`Remove ${asset.title}`}
                    title="Remove"
                    className="photo-action shrink-0"
                  >
                    <Trash2 className="h-4 w-4" aria-hidden="true" />
                  </button>
                )
              }
            />
          ))}
        </div>
      )}

      {assets.length > limit && (
        <div className="text-center">
          <button type="button" onClick={() => setLimit((prev) => prev + PAGE)} className="btn">
            Show more ({(assets.length - limit).toLocaleString('en')} left)
          </button>
        </div>
      )}

      {source === 'samples' && <DatasetTools samples={samples} onAddAssets={onAddAssets} />}
    </div>
  );
}
