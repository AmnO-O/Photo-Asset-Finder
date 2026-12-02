import { useMemo, useRef, useState } from 'react';
import { Upload, Trash2, Plus, Link2 } from 'lucide-react';
import type { GalleryAsset } from '../core/types';
import { parsePinpointAnnotationsJson } from '../core/eda';
import { AssetVisual } from './AssetVisual';
import { extractImageAssetFromFile } from '../utils/imageFeatures';

interface GalleryViewProps {
  gallery: GalleryAsset[];
  referenceIds: string[];
  onAddAssets: (assets: GalleryAsset[]) => void;
  onRemoveCustomAsset: (assetId: string) => void;
  onInspectAsset: (asset: GalleryAsset) => void;
  onAssignReference: (slot: 0 | 1, assetId: string) => void;
}

export function GalleryView({
  gallery,
  referenceIds,
  onAddAssets,
  onRemoveCustomAsset,
  onInspectAsset,
  onAssignReference,
}: GalleryViewProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const jsonInputRef = useRef<HTMLInputElement>(null);
  const [selectedCollection, setSelectedCollection] = useState<string>('All');
  const [searchTerm, setSearchTerm] = useState('');
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);
  const [pinpointOffset, setPinpointOffset] = useState(0);
  const [pinpointTotal, setPinpointTotal] = useState<number | null>(null);
  const [hasMorePinpoint, setHasMorePinpoint] = useState(true);
  const [loadingPinpoint, setLoadingPinpoint] = useState(false);
  const [visibleLimit, setVisibleLimit] = useState(48);

  async function handleLoadPinpoint(loadAll: boolean) {
    if (loadingPinpoint || !hasMorePinpoint) return;
    setLoadingPinpoint(true);
    setUploadError(null);
    setUploadStatus(null);
    try {
      const qs = loadAll
        ? `offset=${pinpointOffset}&all=true`
        : `offset=${pinpointOffset}&limit=24`;
      const res = await fetch(`/api/pinpoint-assets?${qs}`);
      if (!res.ok) {
        throw new Error(`Failed to load PinPoint assets (HTTP ${res.status})`);
      }
      const data = (await res.json()) as {
        assets: GalleryAsset[];
        total: number;
        hasMore: boolean;
      };
      const existingIds = new Set(gallery.map((a) => a.id));
      const fresh = data.assets.filter((a) => !existingIds.has(a.id));
      if (fresh.length > 0) {
        onAddAssets(fresh);
        if (loadAll) {
          setVisibleLimit((prev) => Math.max(prev, gallery.length + fresh.length));
        }
        setUploadStatus(`Parsed ${fresh.length} remote PinPoint image URLs (zero local downloads).`);
      } else if (data.total === 0) {
        setUploadStatus(
          'No local data/pinpoint-dataset/image_attribution.json found on server. Use "Parse PinPoint JSON" to load URLs directly in browser.'
        );
      }
      setPinpointOffset((prev) => prev + data.assets.length);
      setPinpointTotal(data.total);
      setHasMorePinpoint(data.hasMore);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Unable to load PinPoint assets');
    } finally {
      setLoadingPinpoint(false);
    }
  }

  async function handlePinpointJsonFile(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setUploadError(null);
    setUploadStatus(null);
    try {
      const text = await file.text();
      const raw = JSON.parse(text) as unknown;
      const parsed = parsePinpointAnnotationsJson(raw, gallery);
      if (parsed.newAssets.length > 0) {
        onAddAssets(parsed.newAssets);
        setUploadStatus(
          `Parsed ${parsed.newAssets.length} image URLs from ${file.name} directly without downloading.`
        );
      } else {
        setUploadStatus(`All image URLs in ${file.name} are already indexed in the pool.`);
      }
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Unable to parse PinPoint JSON file');
    }
  }

  const collections = useMemo(() => {
    const unique = Array.from(new Set(gallery.map((a) => a.collection)));
    return ['All', ...unique];
  }, [gallery]);

  const filteredAssets = useMemo(() => {
    const q = searchTerm.trim().toLowerCase();
    return gallery.filter((asset) => {
      if (selectedCollection !== 'All' && asset.collection !== selectedCollection) return false;
      if (!q) return true;
      const haystack = `${asset.title} ${asset.collection} ${asset.lighting} ${asset.palette} ${asset.tags.join(' ')}`.toLowerCase();
      return haystack.includes(q);
    });
  }, [gallery, selectedCollection, searchTerm]);

  const displayedAssets = useMemo(
    () => filteredAssets.slice(0, visibleLimit),
    [filteredAssets, visibleLimit]
  );

  async function handleFiles(files: FileList | null) {
    if (!files || files.length === 0) return;
    setUploading(true);
    setUploadError(null);
    setUploadStatus(null);
    try {
      const added: GalleryAsset[] = [];
      for (const file of Array.from(files)) {
        if (!file.type.startsWith('image/')) {
          throw new Error(`Unsupported file type for ${file.name}. Please upload PNG, JPG, or WebP images.`);
        }
        const asset = await extractImageAssetFromFile(file);
        added.push(asset);
      }
      onAddAssets(added);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Unable to index uploaded files');
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  }

  return (
    <div className="mx-auto max-w-[1440px] space-y-8 px-6 py-8">
      <div className="flex animate-fade-up flex-col justify-between gap-6 border-b border-[#E0E0E7] pb-6 md:flex-row md:items-end dark:border-[#24242C]">
        <div>
          <h1 className="font-['Outfit'] text-3xl font-semibold tracking-tight text-[#111114] dark:text-[#F4F4F6]">
            Indexed Asset Pool
          </h1>
          <p className="mt-1.5 max-w-2xl text-sm text-[#686875] dark:text-[#9CA3AF]">
            Browse all {gallery.length} indexed plates, parse PinPoint URL manifests directly without downloading, or upload custom photographs.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <input
            ref={jsonInputRef}
            type="file"
            accept=".json,application/json"
            onChange={(e) => void handlePinpointJsonFile(e)}
            className="hidden"
            id="gallery-pinpoint-json-input"
          />
          <button
            type="button"
            onClick={() => jsonInputRef.current?.click()}
            className="flex whitespace-nowrap items-center gap-2 rounded-md border border-[#D4D4DC] bg-white px-4 py-2.5 text-xs font-medium text-[#111114] transition-colors hover:border-[#9A6700] hover:text-[#9A6700] dark:border-[#2A2A33] dark:bg-[#131317] dark:text-[#F4F4F6] dark:hover:border-[#F2B705] dark:hover:text-[#F2B705]"
          >
            <Link2 className="h-4 w-4" aria-hidden="true" />
            <span>Parse PinPoint JSON</span>
          </button>

          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            multiple
            onChange={(e) => handleFiles(e.target.files)}
            className="hidden"
            id="gallery-upload-input"
          />
          <button
            type="button"
            disabled={uploading}
            onClick={() => fileInputRef.current?.click()}
            className="flex whitespace-nowrap items-center gap-2 rounded-md bg-[#F2B705] px-4 py-2.5 text-xs font-semibold text-[#0A0A0C] transition-colors hover:bg-[#E5AC04] disabled:opacity-50 dark:hover:bg-[#FACC15]"
          >
            <Upload className="h-4 w-4" aria-hidden="true" />
            <span>{uploading ? 'Indexing...' : 'Index Custom Photos'}</span>
          </button>
        </div>
      </div>

      {uploadError && (
        <div
          role="alert"
          className="border border-[#DC2626]/40 bg-[#FEF2F2] p-4 text-sm text-[#991B1B] dark:border-[#DC2626]/50 dark:bg-[#1B1214] dark:text-[#FCA5A5]"
        >
          {uploadError}
        </div>
      )}

      {uploadStatus && (
        <div
          role="status"
          className="border border-[#15803D]/30 bg-[#F0FDF4] p-4 text-sm text-[#166534] dark:border-[#4ADE80]/30 dark:bg-[#0F1E14] dark:text-[#86EFAC]"
        >
          {uploadStatus}
        </div>
      )}

      {/* Collection Filters & Search */}
      <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Filter by collection">
          {collections.map((col) => {
            const active = selectedCollection === col;
            return (
              <button
                key={col}
                type="button"
                onClick={() => setSelectedCollection(col)}
                className={`whitespace-nowrap rounded px-3 py-1.5 text-xs font-medium transition-colors ${
                  active
                    ? 'bg-[#F2B705] text-[#0A0A0C]'
                    : 'border border-[#E0E0E7] bg-white text-[#52525E] hover:text-[#111114] dark:border-[#24242C] dark:bg-[#131317] dark:text-[#9CA3AF] dark:hover:text-[#F4F4F6]'
                }`}
              >
                {col}
              </button>
            );
          })}
        </div>

        <div className="w-full lg:w-72">
          <label htmlFor="gallery-search" className="sr-only">
            Filter gallery by title or lighting
          </label>
          <input
            id="gallery-search"
            type="search"
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            placeholder="Filter by title, lighting, tag..."
            className="w-full border border-[#D4D4DC] bg-white px-3 py-2 text-xs text-[#111114] placeholder:text-[#7A7A88] focus:border-[#D99B00] focus:outline-none dark:border-[#2A2A33] dark:bg-[#131317] dark:text-[#F4F4F6] dark:placeholder:text-[#71717A] dark:focus:border-[#F2B705]"
          />
        </div>
      </div>

      {/* Contact Sheet Grid */}
      {filteredAssets.length === 0 ? (
        <div className="border border-[#E0E0E7] bg-white p-12 text-center dark:border-[#24242C] dark:bg-[#131317]">
          <p className="text-sm font-medium text-[#111114] dark:text-[#F4F4F6]">No assets match your filter</p>
          <p className="mt-1 text-xs text-[#686875] dark:text-[#9CA3AF]">Clear the search input or select All collections.</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-x-6 gap-y-8 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
          {displayedAssets.map((asset, index) => {
            const isRef = referenceIds.includes(asset.id);
            return (
              <article
                key={asset.id}
                className="group hover-lift animate-fade-up space-y-3"
                style={{ animationDelay: `${Math.min(index, 12) * 35}ms` }}
              >
                <button
                  type="button"
                  onClick={() => onInspectAsset(asset)}
                  className="block w-full overflow-hidden border border-[#D4D4DC] bg-white transition-colors duration-300 group-hover:border-[#9A6700] group-hover:shadow-lg dark:border-[#24242C] dark:bg-[#131317] dark:group-hover:border-[#F2B705]/70"
                >
                  <AssetVisual asset={asset} className="aspect-[4/3] w-full" />
                </button>

                <div className="space-y-1">
                  <div className="flex items-baseline justify-between gap-2">
                    <h2 className="truncate text-sm font-medium text-[#111114] dark:text-[#F4F4F6]">{asset.title}</h2>
                    {isRef && (
                      <span className="shrink-0 font-mono text-[11px] text-[#9A6700] dark:text-[#F2B705]">Active Ref</span>
                    )}
                  </div>
                  <p className="truncate text-xs text-[#686875] dark:text-[#9CA3AF]">
                    {asset.collection} <span aria-hidden="true">·</span> {asset.dimensions}
                  </p>
                  <div className="flex items-center justify-between pt-1 text-xs">
                    <div className="flex items-center gap-3">
                      <button
                        type="button"
                        onClick={() => onAssignReference(0, asset.id)}
                        className="text-[#52525E] transition-colors hover:text-[#9A6700] dark:text-[#9CA3AF] dark:hover:text-[#F2B705]"
                      >
                        Use in Slot 1
                      </button>
                      <button
                        type="button"
                        onClick={() => onAssignReference(1, asset.id)}
                        className="text-[#52525E] transition-colors hover:text-[#9A6700] dark:text-[#9CA3AF] dark:hover:text-[#F2B705]"
                      >
                        Slot 2
                      </button>
                    </div>
                    {asset.isCustom && (
                      <button
                        type="button"
                        onClick={() => onRemoveCustomAsset(asset.id)}
                        aria-label={`Remove ${asset.title}`}
                        className="text-[#7A7A88] transition-colors hover:text-[#DC2626] dark:text-[#71717A] dark:hover:text-[#EF4444]"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                    )}
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      )}

      {/* Pagination & Server URL Loaders */}
      <div className="flex flex-wrap items-center justify-center gap-3 pt-4">
        {filteredAssets.length > visibleLimit && (
          <button
            type="button"
            onClick={() => setVisibleLimit((prev) => prev + 48)}
            className="rounded-md border border-[#E0E0E7] bg-white px-4 py-2 text-xs font-medium text-[#111114] transition-colors hover:border-[#9A6700] dark:border-[#24242C] dark:bg-[#131317] dark:text-[#F4F4F6] dark:hover:border-[#F2B705]"
          >
            Show More ({filteredAssets.length - visibleLimit} remaining)
          </button>
        )}

        {hasMorePinpoint && (
          <>
            <button
              type="button"
              disabled={loadingPinpoint}
              onClick={() => void handleLoadPinpoint(false)}
              className="flex items-center gap-2 rounded-md border border-[#E0E0E7] bg-white px-5 py-2.5 text-xs font-semibold text-[#111114] transition-colors hover:border-[#F2B705] hover:bg-[#FFFBEB] disabled:opacity-50 dark:border-[#24242C] dark:bg-[#131317] dark:text-[#F4F4F6] dark:hover:border-[#F2B705] dark:hover:bg-[#1C1C22]"
            >
              <Plus className="h-4 w-4 text-[#9A6700] dark:text-[#F2B705]" aria-hidden="true" />
              <span>
                {loadingPinpoint
                  ? 'Loading PinPoint URLs...'
                  : `Load PinPoint (+24)${pinpointTotal !== null ? ` · ${pinpointOffset}/${pinpointTotal}` : ''}`}
              </span>
            </button>

            <button
              type="button"
              disabled={loadingPinpoint}
              onClick={() => void handleLoadPinpoint(true)}
              className="rounded-md border border-[#D4D4DC] bg-[#F6F6F8] px-4 py-2.5 text-xs font-medium text-[#4B4B57] transition-colors hover:border-[#9A6700] hover:text-[#111114] disabled:opacity-50 dark:border-[#2A2A33] dark:bg-[#0A0A0C] dark:text-[#D4D4D8] dark:hover:border-[#F2B705] dark:hover:text-[#F4F4F6]"
            >
              Load All Server URLs
            </button>
          </>
        )}
      </div>
    </div>
  );
}
