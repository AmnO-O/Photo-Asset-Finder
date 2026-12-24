import type { GalleryAsset } from './types';

export type ReferenceSlot = 0 | 1;

/** The model needs a real image file, so generated plates cannot be references. */
export function canBeReference(asset: GalleryAsset): boolean {
  return Boolean(asset.imageUrl?.trim());
}

/** Put an asset in a slot (or clear the slot with null) and keep at most two unique ids. */
export function nextReferenceIds(prev: string[], slot: ReferenceSlot, assetId: string | null): string[] {
  const next = [...prev];
  if (assetId === null) {
    next.splice(slot, 1);
  } else {
    next[Math.min(slot, next.length)] = assetId;
  }
  return Array.from(new Set(next)).slice(0, 2);
}

/** Only the assets a query uses travel with the request, so its size does not grow with every upload. */
export function assetsForRequest(referenceIds: string[], assets: GalleryAsset[]): GalleryAsset[] {
  const wanted = new Set(referenceIds);
  return assets.filter((asset) => wanted.has(asset.id));
}

/** Ground truth ids that the searched index holds. Null means the index contents are not known yet. */
export function reachableTargets(positiveIds: string[], indexedIds: ReadonlySet<string> | null): string[] {
  const unique = Array.from(new Set(positiveIds));
  return indexedIds ? unique.filter((id) => indexedIds.has(id)) : unique;
}
