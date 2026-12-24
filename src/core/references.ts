import type { GalleryAsset, RetrievalMode } from './types';

export const MAX_REFERENCES = 2;

/** The model needs a real image file, so generated plates cannot be references. */
export function canBeReference(asset: GalleryAsset): boolean {
  return Boolean(asset.imageUrl?.trim());
}

/** Add a photo to the search. When both places are taken, the newest photo replaces the second one. */
export function addReference(references: GalleryAsset[], asset: GalleryAsset): GalleryAsset[] {
  if (references.some((item) => item.id === asset.id)) return references;
  return [...references.slice(0, MAX_REFERENCES - 1), asset];
}

/** Swap one photo and keep its place, for example after a sketch was edited. */
export function replaceReference(references: GalleryAsset[], oldId: string, asset: GalleryAsset): GalleryAsset[] {
  return references.map((item) => (item.id === oldId ? asset : item));
}

/** The search mode follows from the input. Null means there is nothing to search with yet. */
export function modeForQuery(
  referenceCount: number,
  instruction: string
): Extract<RetrievalMode, 'composed' | 'image' | 'text'> | null {
  const hasText = instruction.trim().length > 0;
  if (referenceCount > 0) return hasText ? 'composed' : 'image';
  return hasText ? 'text' : null;
}

/** Ground truth ids that the searched index holds. Null means the index contents are not known yet. */
export function reachableTargets(positiveIds: string[], indexedIds: ReadonlySet<string> | null): string[] {
  const unique = Array.from(new Set(positiveIds));
  return indexedIds ? unique.filter((id) => indexedIds.has(id)) : unique;
}
