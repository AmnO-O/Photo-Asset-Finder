import type { GalleryAsset } from '../core/types';
import { useState } from 'react';
import { ImageOff } from 'lucide-react';

interface AssetVisualProps {
  asset: GalleryAsset;
  className?: string;
  priority?: boolean;
  /** 'contain' shows the whole photo, 'cover' fills the box. */
  fit?: 'cover' | 'contain';
  /** For a grid of tiles: load a smaller file, so a page of photos appears faster. */
  isSmall?: boolean;
}

function StudyPlateSvg({ variant, title }: { variant: NonNullable<GalleryAsset['plateVariant']>; title: string }) {
  if (variant === 'photogram') {
    return (
      <svg
        viewBox="0 0 400 300"
        className="h-full w-full bg-[#09090B]"
        role="img"
        aria-label={title}
      >
        <defs>
          <radialGradient id="pg-glow" cx="46%" cy="44%" r="52%">
            <stop offset="0%" stopColor="#F4F4F6" stopOpacity="0.92" />
            <stop offset="48%" stopColor="#71717A" stopOpacity="0.32" />
            <stop offset="100%" stopColor="#09090B" stopOpacity="0" />
          </radialGradient>
          <linearGradient id="pg-slash" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#E4E4E7" stopOpacity="0.72" />
            <stop offset="100%" stopColor="#27272A" stopOpacity="0.08" />
          </linearGradient>
        </defs>
        <rect width="400" height="300" fill="#0C0C0F" />
        <circle cx="185" cy="135" r="108" fill="url(#pg-glow)" />
        <circle cx="242" cy="170" r="64" fill="#18181B" stroke="#E4E4E7" strokeOpacity="0.35" strokeWidth="1" />
        <polygon points="90,260 220,40 256,40 126,260" fill="url(#pg-slash)" />
        <line x1="36" y1="248" x2="364" y2="248" stroke="#52525B" strokeWidth="1" />
        <text x="36" y="272" fill="#A1A1AA" fontSize="10" fontFamily="JetBrains Mono, monospace">
          PLATE IV · SILVER GELATIN CONTACT
        </text>
      </svg>
    );
  }

  if (variant === 'step-wedge') {
    const steps = Array.from({ length: 11 }, (_, idx) => {
      const lum = Math.round((idx / 10) * 242);
      return { idx, fill: `rgb(${lum}, ${lum}, ${lum})` };
    });
    return (
      <svg
        viewBox="0 0 400 300"
        className="h-full w-full bg-[#111114]"
        role="img"
        aria-label={title}
      >
        <rect width="400" height="300" fill="#111114" />
        <g transform="translate(26, 56)">
          {steps.map((s) => (
            <g key={s.idx} transform={`translate(${s.idx * 31.6}, 0)`}>
              <rect width="30" height="156" fill={s.fill} stroke="#27272A" strokeWidth="0.75" />
              <text
                x="15"
                y="176"
                textAnchor="middle"
                fill="#A1A1AA"
                fontSize="9"
                fontFamily="JetBrains Mono, monospace"
              >
                {s.idx}
              </text>
            </g>
          ))}
        </g>
        <text x="26" y="36" fill="#D4D4D8" fontSize="10" fontFamily="JetBrains Mono, monospace">
          ZONE SYSTEM · D50 SENSITOMETRIC WEDGE
        </text>
        <text x="26" y="268" fill="#71717A" fontSize="9" fontFamily="JetBrains Mono, monospace">
          DMIN 0.08 · DMAX 2.15 · GAMMA 0.65
        </text>
      </svg>
    );
  }

  if (variant === 'elevation') {
    return (
      <svg
        viewBox="0 0 400 300"
        className="h-full w-full bg-[#0F131A]"
        role="img"
        aria-label={title}
      >
        <rect width="400" height="300" fill="#0F131A" />
        <g stroke="#334155" strokeWidth="0.75" opacity="0.6">
          {[60, 120, 180, 240].map((y) => (
            <line key={y} x1="24" y1={y} x2="376" y2={y} />
          ))}
          {[80, 160, 240, 320].map((x) => (
            <line key={x} x1={x} y1="24" x2={x} y2="260" />
          ))}
        </g>
        <path
          d="M 60 230 L 60 120 Q 200 28 340 120 L 340 230 Z"
          fill="none"
          stroke="#93C5FD"
          strokeOpacity="0.75"
          strokeWidth="1.5"
        />
        <line x1="130" y1="74" x2="130" y2="230" stroke="#93C5FD" strokeOpacity="0.55" strokeWidth="1" />
        <line x1="200" y1="54" x2="200" y2="230" stroke="#93C5FD" strokeOpacity="0.75" strokeWidth="1" />
        <line x1="270" y1="74" x2="270" y2="230" stroke="#93C5FD" strokeOpacity="0.55" strokeWidth="1" />
        <line x1="40" y1="230" x2="360" y2="230" stroke="#E2E8F0" strokeWidth="1.2" />
        <text x="40" y="268" fill="#94A3B8" fontSize="9.5" fontFamily="JetBrains Mono, monospace">
          ORTHOGRAPHIC SECTION · STEEL &amp; GLASS SPAN 1:100
        </text>
      </svg>
    );
  }

  // colorimeter
  return (
    <svg
      viewBox="0 0 400 300"
      className="h-full w-full bg-[#0A0A0C]"
      role="img"
      aria-label={title}
    >
      <defs>
        <linearGradient id="kelvin-grad" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stopColor="#EA580C" />
          <stop offset="32%" stopColor="#F2B705" />
          <stop offset="56%" stopColor="#E4E4E7" />
          <stop offset="80%" stopColor="#60A5FA" />
          <stop offset="100%" stopColor="#1D4ED8" />
        </linearGradient>
      </defs>
      <rect width="400" height="300" fill="#0B0C10" />
      <rect x="32" y="64" width="336" height="128" fill="url(#kelvin-grad)" />
      <line x1="32" y1="212" x2="368" y2="212" stroke="#27272A" strokeWidth="1" />
      <text x="32" y="232" fill="#F2B705" fontSize="9.5" fontFamily="JetBrains Mono, monospace">
        2800K TUNGSTEN
      </text>
      <text x="200" y="232" textAnchor="middle" fill="#D4D4D8" fontSize="9.5" fontFamily="JetBrains Mono, monospace">
        5500K DAYLIGHT
      </text>
      <text x="368" y="232" textAnchor="end" fill="#60A5FA" fontSize="9.5" fontFamily="JetBrains Mono, monospace">
        7500K BLUE HOUR
      </text>
    </svg>
  );
}

/** PinPoint signatures (32 hex chars) also resolve on the Pinterest CDN. */
function pinUrlForSignature(signature: string): string | null {
  const clean = signature.trim();
  if (!/^[0-9a-f]{32}$/i.test(clean)) return null;
  return `https://i.pinimg.com/736x/${clean.slice(0, 2)}/${clean.slice(2, 4)}/${clean.slice(4, 6)}/${clean}.jpg`;
}

export function AssetVisual({ asset, className = '', priority = false, fit = 'cover', isSmall = false }: AssetVisualProps) {
  const [failedCount, setFailedCount] = useState(0);

  // Try these in order. Flickr rate-limits bulk hotlinks (HTTP 429), so the last one is the CDN mirror.
  const sources: string[] = [];
  if (asset.imageUrl) {
    if (isSmall) sources.push(asset.imageUrl.replace('//i.pinimg.com/736x/', '//i.pinimg.com/474x/'));
    sources.push(asset.imageUrl);
    const mirrorUrl = pinUrlForSignature(asset.id);
    if (mirrorUrl) sources.push(mirrorUrl);
  }
  const src = [...new Set(sources)][failedCount];

  if (asset.kind === 'plate' && asset.plateVariant) {
    return (
      <div className={`relative overflow-hidden bg-[#E9E9EF] dark:bg-[#1A1A20] ${className}`}>
        <StudyPlateSvg variant={asset.plateVariant} title={asset.title} />
      </div>
    );
  }

  if (!src) {
    return (
      <div
        className={`flex flex-col items-center justify-center gap-2 bg-gradient-to-br from-[#ECECF0] to-[#E2E2E8] p-4 text-center dark:from-[#16161B] dark:to-[#0D0D10] ${className}`}
      >
        <ImageOff className="h-5 w-5 text-[#686875] dark:text-[#9CA3AF]" aria-hidden="true" />
        <span className="text-xs font-medium text-[#4B4B57] dark:text-[#A1A1AA]">{asset.title}</span>
      </div>
    );
  }

  return (
    <div className={`relative overflow-hidden bg-[#E9E9EF] dark:bg-[#1A1A20] ${className}`}>
      <img
        src={src}
        alt={asset.title}
        referrerPolicy="no-referrer"
        loading={priority ? 'eager' : 'lazy'}
        onError={() => setFailedCount((count) => count + 1)}
        draggable={false}
        className={
          fit === 'contain'
            ? 'h-full w-full object-contain'
            : 'h-full w-full scale-[1.02] object-cover transition-transform duration-200 ease-out group-hover:scale-[1.04]'
        }
      />
    </div>
  );
}
