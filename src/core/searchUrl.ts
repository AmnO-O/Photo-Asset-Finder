import { CURATED_GALLERY } from '../data/gallery';
import { signatureToPinUrl } from './eda';
import type { GalleryAsset } from './types';

export type View = 'search' | 'browse' | 'benchmarks' | 'pipeline' | 'eda';

export const SPACE_COLLECTION = 'PinPoint dataset';

const VIEWS: readonly View[] = ['search', 'browse', 'benchmarks', 'pipeline', 'eda'];
const SIGNATURE = /^[0-9a-f]{32}$/;
const MAX_TEXT = 600;
const CURATED_BY_ID = new Map(CURATED_GALLERY.map((asset) => [asset.id, asset]));

export interface SearchQuery {
  references: GalleryAsset[];
  instruction: string;
}

export interface UrlState {
  view: View;
  instruction: string;
  references: GalleryAsset[];
  /** The search used an uploaded photo or a sketch, which a link cannot carry. */
  usedOwnPhoto: boolean;
}

/** A photo from the searched gallery. The dataset has no captions, so the short id is the name. */
export function makeSpaceAsset(id: string, imageUrl = signatureToPinUrl(id)): GalleryAsset {
  return {
    id,
    title: `Photo ${id.slice(0, 8)}`,
    collection: SPACE_COLLECTION,
    year: '',
    medium: '',
    dimensions: '',
    lighting: '',
    palette: '',
    tags: [],
    kind: 'photo',
    imageUrl,
    poolerOutput: new Array<number>(64).fill(0),
  };
}

/** Rebuild a photo from its id alone. Uploads and sketches live only in this browser tab. */
export function resolveAsset(id: string): GalleryAsset | null {
  return CURATED_BY_ID.get(id) ?? (SIGNATURE.test(id) ? makeSpaceAsset(id) : null);
}

/** True when the id is enough to find the photo again later. */
export function isShareable(asset: GalleryAsset): boolean {
  return resolveAsset(asset.id) !== null;
}

export function queryKey({ references, instruction }: SearchQuery): string {
  return JSON.stringify([references.map((asset) => asset.id), instruction.trim()]);
}

export function searchUrl({ references, instruction }: SearchQuery): string {
  const params = new URLSearchParams();
  const text = instruction.trim();
  if (text) params.set('q', text);
  for (const asset of references) {
    if (isShareable(asset)) params.append('photo', asset.id);
    else params.set('own', '1');
  }
  const query = params.toString();
  return query ? `/?${query}` : '/';
}

export function viewUrl(view: View): string {
  return view === 'search' ? '/' : `/?view=${view}`;
}

export function parseUrl(search: string): UrlState {
  const params = new URLSearchParams(search);
  const view = VIEWS.find((item) => item === params.get('view')) ?? 'search';
  const references = Array.from(new Set(params.getAll('photo')))
    .map(resolveAsset)
    .filter((asset): asset is GalleryAsset => asset !== null)
    .slice(0, 2);
  return {
    view,
    instruction: (params.get('q') ?? '').slice(0, MAX_TEXT),
    references,
    usedOwnPhoto: params.get('own') === '1',
  };
}
