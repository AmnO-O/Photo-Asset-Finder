import { useMemo, useRef, useState } from 'react';
import { Upload, Trash2, Plus, Link2 } from 'lucide-react';
import type { GalleryAsset } from '../core/types';
import { parsePinpointAnnotationsJson } from '../core/eda';
import { AssetVisual } from './AssetVisual';
import { canBeReference } from '../core/references';
import { extractImageAssetFromFile } from '../utils/imageFeatures';

interface GalleryViewProps {
  gallery: GalleryAsset[];
  referenceIds: string[];
  onAddAssets: (assets: GalleryAsset[]) => void;
  onRemoveCustomAsset: (assetId: string) => void;
  onInspectAsset: (asset: GalleryAsset) => void;
  onAssignReference: (slot: 0 | 1, assetId: string) => void;
}

type GallerySource = 'local' | 'hf';

function makeHfAsset(image: { id: string; url: string }): GalleryAsset {
  const sig = image.id;
  return {
    id: sig,
    title: `PinPoint ${sig.slice(0, 8)}`,
    collection: 'Hugging Face Space gallery',
    year: '2026',
    medium: 'PinPoint gallery',
    dimensions: 'Remote URL',
    lighting: 'BGE-VL gallery',
    palette: 'Pinterest CDN',
    tags: ['huggingface', 'bge-vl', 'pinpoint'],
    kind: 'photo',
    imageUrl: image.url,
    poolerOutput: new Array<number>(64).fill(0),
    isCustom: true,
  };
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

  // Space gallery: fetched only after the user opens this view.
  const [source, setSource] = useState<GallerySource>('local');
  const [hfAssets, setHfAssets] = useState<GalleryAsset[] | null>(null);
  const [hfTotal, setHfTotal] = useState<number>(0);
  const [hfLoading, setHfLoading] = useState(false);
  const [hfError, setHfError] = useState<string | null>(null);
  const [hfVisibleLimit, setHfVisibleLimit] = useState(48);

  async function handleSelectSource(next: GallerySource) {
    setSource(next);
    if (next !== 'hf' || hfAssets !== null || hfLoading) return;
    setHfLoading(true);
    setHfError(null);
    try {
      const res = await fetch('/api/hf-gallery');
      if (!res.ok) {
        const data = (await res.json().catch(() => null)) as { error?: string } | null;
        throw new Error(data?.error || `Failed to load Space gallery (HTTP ${res.status})`);
      }
      const data = (await res.json()) as { count: number; images: Array<{ id: string; url: string }> };
      setHfAssets(data.images.map(makeHfAsset));
      setHfTotal(data.count || data.images.length);
    } catch (err) {
      setHfError(err instanceof Error ? err.message : 'Unable to load Space gallery');
    } finally {
      setHfLoading(false);
    }
  }

  function ensureAssetInPool(asset: GalleryAsset) {
    if (!gallery.some((a) => a.id === asset.id)) onAddAssets([asset]);
  }

  function handleUseHfAsset(slot: 0 | 1, asset: GalleryAsset) {
    ensureAssetInPool(asset);
    onAssignReference(slot, asset.id);
  }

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

  const displayedHfAssets = useMemo(
    () => (hfAssets ?? []).slice(0, hfVisibleLimit),
    [hfAssets, hfVisibleLimit]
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
          <p className="micro-label">Stage 0 · pooler cache</p>
          <h1 className="mt-1 font-['Outfit'] text-3xl font-semibold tracking-tight text-[#111114] dark:text-[#F4F4F6]">
            Indexed Asset Pool
          </h1>
          <p className="mt-1.5 max-w-2xl text-sm text-[#686875] dark:text-[#9CA3AF]">
            Browse the 18 indexed local images, or open the 2,000-image BGE-VL Space gallery. Images load from their
            public URLs; no image files are stored in the web app.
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
            className="flex items-center gap-2 rounded-lg border border-[#DCDCE4] bg-white px-4 py-2.5 text-xs font-medium whitespace-nowrap text-[#111114] transition-colors hover:border-[#D99B00] hover:text-[#9A6700] dark:border-[#2A2A33] dark:bg-[#131317] dark:text-[#F4F4F6] dark:hover:border-[#F2B705] dark:hover:text-[#F2B705]"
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
            className="flex items-center gap-2 rounded-lg bg-[#F2B705] px-4 py-2.5 text-xs font-semibold whitespace-nowrap text-[#0A0A0C] shadow-[0_10px_24px_-16px_rgba(242,183,5,0.95)] transition-all hover:bg-[#E5AC04] disabled:opacity-50 dark:hover:bg-[#FACC15]"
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

      {/* Gallery source switcher: Space gallery loads on first click only */}
      <div
        role="tablist"
        aria-label="Gallery source"
        className="grid max-w-xl grid-cols-2 gap-1 rounded-xl border border-[#E6E6EC] bg-[#F1F1F5] p-1 dark:border-[#26262F] dark:bg-[#0A0A0C]"
      >
        {(
          [
            { id: 'local', label: `Local pool (${gallery.length})` },
            {
              id: 'hf',
              label: hfAssets !== null ? `BGE-VL Space gallery (${hfTotal})` : 'BGE-VL Space gallery',
            },
          ] as Array<{ id: GallerySource; label: string }>
        ).map((item) => {
          const active = source === item.id;
          return (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => void handleSelectSource(item.id)}
              className={`whitespace-nowrap rounded-lg px-3 py-2 text-xs font-medium transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-[#F2B705] ${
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

      {source === 'local' && (
        <>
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
                    className={`chip whitespace-nowrap ${active ? 'chip-active' : ''}`}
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
                className="field"
              />
            </div>
          </div>

          {/* Contact Sheet Grid */}
          {filteredAssets.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-[#DCDCE4] bg-white/60 px-6 py-14 text-center dark:border-[#2A2A33] dark:bg-[#0F0F13]/60">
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
                      className="relative block w-full overflow-hidden rounded-xl border border-[#E3E3EA] bg-white shadow-[0_1px_2px_rgba(16,16,24,0.04),0_18px_40px_-34px_rgba(16,16,24,0.6)] transition-all duration-300 group-hover:-translate-y-0.5 group-hover:border-[#D99B00]/70 dark:border-[#24242C] dark:bg-[#131317] dark:group-hover:border-[#F2B705]/60"
                    >
                      <AssetVisual asset={asset} className="aspect-[4/3] w-full" />
                      {isRef && (
                        <span className="absolute top-2 left-2 rounded-full bg-[#F2B705] px-2 py-0.5 text-[10px] font-semibold text-[#0A0A0C]">
                          REF
                        </span>
                      )}
                    </button>

                    <div className="space-y-1">
                      <div className="flex items-baseline justify-between gap-2">
                        <h2 className="truncate text-sm font-medium text-[#111114] dark:text-[#F4F4F6]">{asset.title}</h2>
                        {isRef && (
                          <span className="shrink-0 font-mono text-[11px] text-[#9A6700] dark:text-[#F2B705]">Active</span>
                        )}
                      </div>
                      <p className="truncate text-xs text-[#686875] dark:text-[#9CA3AF]">
                        {asset.collection} <span aria-hidden="true">·</span> {asset.dimensions}
                      </p>
                      <div className="flex items-center justify-between pt-1 text-xs">
                        {canBeReference(asset) ? (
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
                        ) : (
                          <span className="text-[#686875] dark:text-[#9CA3AF]">Drawing, not usable as a reference</span>
                        )}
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
                className="rounded-lg border border-[#E0E0E7] bg-white px-4 py-2 text-xs font-medium text-[#111114] transition-colors hover:border-[#D99B00] dark:border-[#24242C] dark:bg-[#131317] dark:text-[#F4F4F6] dark:hover:border-[#F2B705]"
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
                  className="flex items-center gap-2 rounded-lg border border-[#E0E0E7] bg-white px-5 py-2.5 text-xs font-semibold text-[#111114] transition-colors hover:border-[#F2B705] hover:bg-[#FFFBEB] disabled:opacity-50 dark:border-[#24242C] dark:bg-[#131317] dark:text-[#F4F4F6] dark:hover:border-[#F2B705] dark:hover:bg-[#1C1C22]"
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
                  className="rounded-lg border border-[#DCDCE4] bg-[#F6F6F8] px-4 py-2.5 text-xs font-medium text-[#4B4B57] transition-colors hover:border-[#D99B00] hover:text-[#111114] disabled:opacity-50 dark:border-[#2A2A33] dark:bg-[#0A0A0C] dark:text-[#D4D4D8] dark:hover:border-[#F2B705] dark:hover:text-[#F4F4F6]"
                >
                  Load All Server URLs
                </button>
              </>
            )}
          </div>
        </>
      )}

      {source === 'hf' && (
        <>
          {hfLoading && (
            <div className="rounded-2xl border border-dashed border-[#DCDCE4] bg-white/60 px-6 py-14 text-center dark:border-[#2A2A33] dark:bg-[#0F0F13]/60">
              <p className="text-sm font-medium text-[#111114] dark:text-[#F4F4F6]">Loading the 2,000-image Space gallery...</p>
              <p className="mt-1 text-xs text-[#686875] dark:text-[#9CA3AF]">This happens once per page visit.</p>
            </div>
          )}

          {hfError && (
            <div
              role="alert"
              className="border border-[#DC2626]/40 bg-[#FEF2F2] p-4 text-sm text-[#991B1B] dark:border-[#DC2626]/50 dark:bg-[#1B1214] dark:text-[#FCA5A5]"
            >
              {hfError}
            </div>
          )}

          {hfAssets !== null && (
            <>
              <p className="text-xs text-[#686875] dark:text-[#9CA3AF]">
                {hfTotal} PinPoint images indexed by the fine-tuned BGE-VL model on the Hugging Face Space. Thumbnails
                load from the Pinterest CDN. Use any image as a reference; the Space searches all {hfTotal} images.
              </p>

              <div className="grid grid-cols-1 gap-x-6 gap-y-8 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
                {displayedHfAssets.map((asset) => {
                  const isRef = referenceIds.includes(asset.id);
                  return (
                    <article key={asset.id} className="group hover-lift space-y-3">
                      <button
                        type="button"
                        onClick={() => {
                          ensureAssetInPool(asset);
                          onInspectAsset(asset);
                        }}
                        className="relative block w-full overflow-hidden rounded-xl border border-[#E3E3EA] bg-white shadow-[0_1px_2px_rgba(16,16,24,0.04),0_18px_40px_-34px_rgba(16,16,24,0.6)] transition-all duration-300 group-hover:-translate-y-0.5 group-hover:border-[#D99B00]/70 dark:border-[#24242C] dark:bg-[#131317] dark:group-hover:border-[#F2B705]/60"
                      >
                        <AssetVisual asset={asset} className="aspect-[4/3] w-full" />
                        {isRef && (
                          <span className="absolute top-2 left-2 rounded-full bg-[#F2B705] px-2 py-0.5 text-[10px] font-semibold text-[#0A0A0C]">
                            REF
                          </span>
                        )}
                      </button>

                      <div className="space-y-1">
                        <div className="flex items-baseline justify-between gap-2">
                          <h2 className="truncate text-sm font-medium text-[#111114] dark:text-[#F4F4F6]">{asset.title}</h2>
                          {isRef && (
                            <span className="shrink-0 font-mono text-[11px] text-[#9A6700] dark:text-[#F2B705]">Active</span>
                          )}
                        </div>
                        <p className="truncate font-mono text-[11px] text-[#686875] dark:text-[#9CA3AF]">{asset.id}</p>
                        <div className="flex items-center gap-3 pt-1 text-xs">
                          <button
                            type="button"
                            onClick={() => handleUseHfAsset(0, asset)}
                            className="text-[#52525E] transition-colors hover:text-[#9A6700] dark:text-[#9CA3AF] dark:hover:text-[#F2B705]"
                          >
                            Use in Slot 1
                          </button>
                          <button
                            type="button"
                            onClick={() => handleUseHfAsset(1, asset)}
                            className="text-[#52525E] transition-colors hover:text-[#9A6700] dark:text-[#9CA3AF] dark:hover:text-[#F2B705]"
                          >
                            Slot 2
                          </button>
                        </div>
                      </div>
                    </article>
                  );
                })}
              </div>

              {(hfAssets?.length ?? 0) > hfVisibleLimit && (
                <div className="flex justify-center pt-4">
                  <button
                    type="button"
                    onClick={() => setHfVisibleLimit((prev) => prev + 48)}
                    className="rounded-lg border border-[#E0E0E7] bg-white px-4 py-2 text-xs font-medium text-[#111114] transition-colors hover:border-[#D99B00] dark:border-[#24242C] dark:bg-[#131317] dark:text-[#F4F4F6] dark:hover:border-[#F2B705]"
                  >
                    Show More ({(hfAssets?.length ?? 0) - hfVisibleLimit} remaining)
                  </button>
                </div>
              )}
            </>
          )}
        </>
      )}
    </div>
  );
}
