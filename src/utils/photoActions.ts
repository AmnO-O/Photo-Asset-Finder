import { SPACE_COLLECTION } from '../core/searchUrl';
import { SKETCH_COLLECTION } from '../core/sketch';
import type { GalleryAsset } from '../core/types';

/** Things a person can do with any photo, shared by the cards and the detail view. */
export interface PhotoActions {
  isSaved: (asset: GalleryAsset) => boolean;
  onToggleSave: (asset: GalleryAsset) => void;
  onCopyLink: (asset: GalleryAsset) => void;
  onMoreLikeThis: (asset: GalleryAsset) => void;
  onDescribeChange: (asset: GalleryAsset) => void;
  onAddToSearch: (asset: GalleryAsset) => void;
}

export const UPLOAD_COLLECTION = 'Uploaded Session';

export function isOwnPhoto(asset: GalleryAsset): boolean {
  return asset.collection === UPLOAD_COLLECTION || asset.collection === SKETCH_COLLECTION;
}

/** With only sketches there is no photo to change, so the text says what to find. */
export function isSketchOnly(references: GalleryAsset[]): boolean {
  return references.length > 0 && references.every((asset) => asset.collection === SKETCH_COLLECTION);
}

/** Address of the original image, or null for photos that only exist in this tab. */
export function originalUrl(asset: GalleryAsset): string | null {
  const url = asset.imageUrl;
  if (!url || url.startsWith('data:')) return null;
  return new URL(url, window.location.origin).href;
}

/** Pinterest blocks cross-site downloads, so gallery photos go through our own server. */
export function downloadUrl(asset: GalleryAsset): string | null {
  if (asset.collection === SPACE_COLLECTION) return `/api/photos/${asset.id}`;
  const url = asset.imageUrl;
  return url && (url.startsWith('data:') || url.startsWith('/')) ? url : null;
}

export function readStored<T>(key: string, fallback: T): T {
  try {
    const raw = window.localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}

export function writeStored(key: string, value: unknown): void {
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Storage can be full or blocked; the feature then lasts for this visit only.
  }
}
