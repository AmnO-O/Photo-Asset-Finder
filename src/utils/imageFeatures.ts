import type { GalleryAsset } from '../core/types';
import { POOLER_DIM } from '../core/retrieval';
import { UPLOAD_COLLECTION } from './photoActions';

/** The model resizes to a few hundred pixels, so larger uploads only slow the request down. */
const MAX_UPLOAD_SIDE = 1280;
const MAX_DATA_URL_LENGTH = 2_000_000;

/** Re-encode big uploads as a smaller JPEG. Small images stay untouched. */
function shrinkForUpload(img: HTMLImageElement, dataUrl: string): string {
  const longestSide = Math.max(img.naturalWidth, img.naturalHeight);
  if (longestSide <= MAX_UPLOAD_SIDE && dataUrl.length <= MAX_DATA_URL_LENGTH) return dataUrl;

  const scale = Math.min(1, MAX_UPLOAD_SIDE / Math.max(1, longestSide));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(img.naturalWidth * scale));
  canvas.height = Math.max(1, Math.round(img.naturalHeight * scale));
  const ctx = canvas.getContext('2d');
  if (!ctx) return dataUrl;
  ctx.fillStyle = '#FFFFFF'; // JPEG has no transparency
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL('image/jpeg', 0.88);
}

/**
 * Extract a deterministic 64-dim Stage 0 visual pooler vector from an uploaded image
 * using an offscreen 64x64 HTMLCanvasElement (luminance, warmth, channel balance, edge contrast).
 */
export async function extractImageAssetFromFile(file: File): Promise<GalleryAsset> {
  const dataUrl = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error(`Unable to read file: ${file.name}`));
    reader.readAsDataURL(file);
  });

  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error(`Invalid image format: ${file.name}`));
    el.src = dataUrl;
  });

  const size = 48;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Canvas 2D context unavailable');
  }
  ctx.drawImage(img, 0, 0, size, size);
  const { data } = ctx.getImageData(0, 0, size, size);

  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let sumLum = 0;
  let sumLumSq = 0;
  let edgeEnergy = 0;

  const totalPixels = size * size;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = (y * size + x) * 4;
      const r = data[idx] / 255;
      const g = data[idx + 1] / 255;
      const b = data[idx + 2] / 255;
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      sumR += r;
      sumG += g;
      sumB += b;
      sumLum += lum;
      sumLumSq += lum * lum;
      if (x > 0) {
        const prevIdx = (y * size + (x - 1)) * 4;
        const prevLum =
          (0.299 * data[prevIdx] + 0.587 * data[prevIdx + 1] + 0.114 * data[prevIdx + 2]) / 255;
        edgeEnergy += Math.abs(lum - prevLum);
      }
    }
  }

  const avgR = sumR / totalPixels;
  const avgG = sumG / totalPixels;
  const avgB = sumB / totalPixels;
  const avgLum = sumLum / totalPixels;
  const contrast = Math.sqrt(Math.max(0, sumLumSq / totalPixels - avgLum * avgLum));
  const avgEdge = edgeEnergy / totalPixels;
  const warmth = avgR - avgB;
  const greenDominance = avgG - (avgR + avgB) * 0.5;

  const pooler = new Array<number>(POOLER_DIM).fill(0);
  // Map color, luminance, and texture measurements onto our Stage 0 semantic channels
  pooler[12] = 1 - Math.abs(warmth) * 2; // neutral stone
  pooler[13] = Math.max(0, -warmth * 2.5); // cool slate / blue
  pooler[14] = Math.max(0, (0.55 - avgLum) * 2); // deep charcoal / dark
  pooler[15] = Math.max(0, warmth * 2.2) * (avgLum < 0.45 ? 1.2 : 0.7); // warm amber / glow
  pooler[16] = Math.max(0, greenDominance * 3.0); // emerald green
  pooler[17] = Math.max(0, warmth * 2.0) * (avgLum >= 0.45 ? 1.1 : 0.6); // warm ochre
  pooler[24] = Math.min(1, avgEdge * 4.5); // geometric linear detail
  pooler[28] = Math.min(1, contrast * 3.0); // sharp medium-format contrast
  pooler[29] = Math.max(0, 1 - contrast * 3.2); // soft mist / diffused

  // Fill residual texture bins (32..63) from coarse 4x4 grid luminance samples
  for (let gy = 0; gy < 4; gy++) {
    for (let gx = 0; gx < 4; gx++) {
      const sx = Math.floor((gx + 0.5) * (size / 4));
      const sy = Math.floor((gy + 0.5) * (size / 4));
      const pidx = (sy * size + sx) * 4;
      const cellLum = (0.299 * data[pidx] + 0.587 * data[pidx + 1] + 0.114 * data[pidx + 2]) / 255;
      pooler[32 + gy * 4 + gx] = cellLum - avgLum;
      pooler[48 + gy * 4 + gx] = (data[pidx] - data[pidx + 2]) / 255;
    }
  }

  const cleanName = file.name.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').trim() || 'Uploaded Frame';
  const tags: string[] = ['custom', 'uploaded'];
  if (warmth > 0.08) tags.push('warm', 'amber', 'ochre');
  else if (warmth < -0.05) tags.push('cool', 'slate', 'blue');
  else tags.push('neutral', 'monochrome');
  if (greenDominance > 0.05) tags.push('green', 'botanical');
  if (avgLum < 0.35) tags.push('dark', 'night', 'shadow');
  if (contrast > 0.24) tags.push('high-contrast', 'geometric');

  const lightingLabel =
    avgLum < 0.32 ? 'Low-key shadow illumination' : warmth > 0.08 ? 'Warm directional light' : 'Balanced diffused light';
  const paletteLabel =
    warmth > 0.08 ? 'Warm amber tones' : warmth < -0.05 ? 'Cool slate spectrum' : 'Neutral tonal range';

  return {
    id: `custom-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`,
    title: cleanName,
    collection: UPLOAD_COLLECTION,
    year: String(new Date().getFullYear()),
    medium: `User Upload · ${file.type.replace('image/', '').toUpperCase() || 'IMG'}`,
    dimensions: `${img.naturalWidth} × ${img.naturalHeight}`,
    lighting: lightingLabel,
    palette: paletteLabel,
    tags,
    kind: 'photo',
    imageUrl: shrinkForUpload(img, dataUrl),
    poolerOutput: pooler,
    isCustom: true,
  };
}
