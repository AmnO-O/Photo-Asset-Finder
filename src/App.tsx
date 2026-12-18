import { useCallback, useEffect, useMemo, useState } from 'react';
import { CURATED_GALLERY, EDA_BENCHMARK_QUERIES, PRESET_QUERIES } from './data/gallery';
import { extractImageAssetFromFile } from './utils/imageFeatures';
import type {
  BenchmarkQuery,
  GalleryAsset,
  PresetQuery,
  RankedMatch,
  RetrievalMode,
  RetrievalResponse,
} from './core/types';
import { TopBar, type ActiveTab, type ThemeMode } from './components/TopBar';
import { StudioView } from './components/StudioView';
import { EdaView } from './components/EdaView';
import { GalleryView } from './components/GalleryView';
import { BenchmarksView } from './components/BenchmarksView';
import { PipelineView } from './components/PipelineView';
import { LightboxModal } from './components/LightboxModal';

export function App() {
  const [theme, setTheme] = useState<ThemeMode>(() => {
    if (typeof document !== 'undefined') {
      return document.documentElement.classList.contains('dark') ? 'dark' : 'light';
    }
    return 'dark';
  });

  const [activeTab, setActiveTab] = useState<ActiveTab>('studio');
  const [customAssets, setCustomAssets] = useState<GalleryAsset[]>([]);
  const [edaQueries, setEdaQueries] = useState<BenchmarkQuery[]>(EDA_BENCHMARK_QUERIES);
  const [activeBenchmark, setActiveBenchmark] = useState<BenchmarkQuery | null>(null);
  const gallery = useMemo(() => [...CURATED_GALLERY, ...customAssets], [customAssets]);

  const [referenceIds, setReferenceIds] = useState<string[]>(PRESET_QUERIES[0].referenceIds);
  const [instruction, setInstruction] = useState<string>(PRESET_QUERIES[0].instruction);
  const [mode, setMode] = useState<RetrievalMode>(() => {
    try {
      const saved = window.localStorage.getItem('paf-mode');
      if (saved === 'composed' || saved === 'image' || saved === 'sketch' || saved === 'text') return saved;
    } catch {
      // ignore storage errors
    }
    return PRESET_QUERIES[0].mode;
  });
  const [topKChoice, setTopKChoice] = useState<5 | 10 | 20 | 'all'>('all');
  const [pinpointAvailable, setPinpointAvailable] = useState(false);

  const [results, setResults] = useState<RetrievalResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [isUploadingRef, setIsUploadingRef] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [inspectedAsset, setInspectedAsset] = useState<GalleryAsset | null>(null);
  const [inspectedMatch, setInspectedMatch] = useState<RankedMatch | null>(null);

  useEffect(() => {
    try {
      localStorage.setItem('paf-mode', mode);
    } catch {
      // ignore storage errors
    }
  }, [mode]);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'dark') {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
    try {
      localStorage.setItem('paf-theme', theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  const executeRetrieval = useCallback(
    async (overrides?: { mode?: RetrievalMode; referenceIds?: string[]; instruction?: string; customAssetsOverride?: GalleryAsset[] }) => {
      const activeMode = overrides?.mode ?? mode;
      const activeRefs = overrides?.referenceIds ?? referenceIds;
      const activeInstr = overrides?.instruction ?? instruction;
      const activeCustom = overrides?.customAssetsOverride ?? customAssets;

      if (activeMode !== 'text' && activeRefs.length === 0) {
        setError('Select at least one reference image, or switch to Text mode.');
        return;
      }
      if (activeMode === 'text' && activeInstr.trim().length === 0) {
        setError('Enter a text query to search the gallery.');
        return;
      }
      if (activeMode === 'composed' && activeInstr.trim().length === 0) {
        setError('The Hugging Face model needs a text instruction in Composed mode. Use Image mode or add text.');
        return;
      }

      setIsLoading(true);
      setError(null);

      try {
        // Fine-tuned BGE-VL behind the Hugging Face Space. No local fallback on error.
        const res = await fetch('/api/hf-retrieve', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            referenceIds: activeRefs,
            instruction: activeInstr,
            mode: activeMode,
            topK: topKChoice === 'all' ? 50 : topKChoice,
            customAssets: activeCustom,
          }),
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.error || `Server responded with ${res.status}`);
        }
        setResults(data as RetrievalResponse);
      } catch (err) {
        setResults(null);
        setError(err instanceof Error ? err.message : 'Hugging Face model error');
      } finally {
        setIsLoading(false);
      }
    },
    [mode, referenceIds, instruction, customAssets, topKChoice]
  );

  // Hide the PinPoint EDA panel when the licensed dataset is not on the server.
  useEffect(() => {
    let cancelled = false;
    fetch('/api/health')
      .then((res) => (res.ok ? res.json() : null))
      .then((data: { ok?: boolean; pinpointData?: boolean } | null) => {
        if (!cancelled && data?.ok) setPinpointAvailable(Boolean(data.pinpointData));
      })
      .catch(() => {
        // Keep the EDA panel hidden when the health check fails.
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Run initial query on first mount so the Studio opens populated
  useEffect(() => {
    void executeRetrieval();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function computeNextRefs(prev: string[], slot: 0 | 1, assetId: string | null): string[] {
    const next = [...prev];
    if (assetId === null) {
      next.splice(slot, 1);
    } else if (slot === 0) {
      next[0] = assetId;
    } else {
      if (next.length === 0) {
        next[0] = assetId;
      } else {
        next[1] = assetId;
      }
    }
    return Array.from(new Set(next)).slice(0, 2);
  }

  function handleChangeReference(slot: 0 | 1, assetId: string | null) {
    setReferenceIds((prev) => {
      const deduped = computeNextRefs(prev, slot, assetId);
      if (mode === 'text' && deduped.length > 0) {
        setMode('composed');
      }
      return deduped;
    });
  }

  async function handleUploadReference(file: File, targetSlot?: 0 | 1) {
    if (!file.type.startsWith('image/')) {
      setError(`Unsupported file type for ${file.name}. Please upload PNG, JPG, or WebP images.`);
      return;
    }
    setIsUploadingRef(true);
    setError(null);
    try {
      const newAsset = await extractImageAssetFromFile(file);
      const nextCustom = [...customAssets, newAsset];
      setCustomAssets(nextCustom);

      const resolvedSlot: 0 | 1 =
        targetSlot !== undefined ? targetSlot : referenceIds.length === 0 ? 0 : referenceIds.length === 1 ? 1 : 0;
      const nextRefs = computeNextRefs(referenceIds, resolvedSlot, newAsset.id);
      const nextMode: RetrievalMode = mode === 'text' ? 'composed' : mode;
      setReferenceIds(nextRefs);
      if (mode === 'text') setMode('composed');

      await executeRetrieval({
        referenceIds: nextRefs,
        mode: nextMode,
        customAssetsOverride: nextCustom,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to upload reference image');
    } finally {
      setIsUploadingRef(false);
    }
  }

  function handleApplyPreset(preset: PresetQuery) {
    setActiveBenchmark(null);
    setReferenceIds(preset.referenceIds);
    setInstruction(preset.instruction);
    setMode(preset.mode);
    void executeRetrieval({
      referenceIds: preset.referenceIds,
      instruction: preset.instruction,
      mode: preset.mode,
    });
  }

  const handleImportPinpointData = useCallback((importedQueries: BenchmarkQuery[], newAssets: GalleryAsset[]) => {
    if (newAssets.length > 0) {
      setCustomAssets((prev) => {
        const seen = new Set([...CURATED_GALLERY, ...prev].map((a) => a.id));
        const fresh = newAssets.filter((a) => !seen.has(a.id));
        return fresh.length > 0 ? [...prev, ...fresh] : prev;
      });
    }
    if (importedQueries.length > 0) {
      setEdaQueries((prev) => {
        const byId = new Map(prev.map((q) => [q.queryId, q]));
        for (const q of importedQueries) {
          byId.set(q.queryId, q);
        }
        return Array.from(byId.values());
      });
    }
  }, []);

  const handleTestPinpointQuery = useCallback(
    (query: BenchmarkQuery, assets: GalleryAsset[]) => {
      const mergedCustom = [...customAssets];
      const seen = new Set([...CURATED_GALLERY, ...mergedCustom].map((a) => a.id));
      for (const asset of assets) {
        if (seen.has(asset.id)) continue;
        seen.add(asset.id);
        mergedCustom.push(asset);
      }
      setCustomAssets(mergedCustom);

      const nextRefs = query.referenceIds.slice(0, 2);
      setActiveBenchmark(query);
      setReferenceIds(nextRefs);
      setInstruction(query.instruction);
      setMode('composed');
      setTopKChoice(10);
      setActiveTab('studio');
      void executeRetrieval({
        referenceIds: nextRefs,
        instruction: query.instruction,
        mode: 'composed',
        customAssetsOverride: mergedCustom,
      });
    },
    [customAssets, executeRetrieval]
  );

  function handleTestBenchmarkInStudio(query: BenchmarkQuery) {
    const nextRefs = query.referenceIds.slice(0, 2);
    setActiveBenchmark(query);
    setReferenceIds(nextRefs);
    setInstruction(query.instruction);
    setMode('composed');
    setTopKChoice(10);
    setActiveTab('studio');
    void executeRetrieval({
      referenceIds: nextRefs,
      instruction: query.instruction,
      mode: 'composed',
    });
  }

  // Optional helper: rewrite the query text with a free LLM. Ranking stays with the retrieval engine.
  async function improveQuery(text: string): Promise<{ instruction: string; model: string }> {
    const res = await fetch('/api/improve-query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ instruction: text, mode }),
    });
    const data = (await res.json().catch(() => ({}))) as { instruction?: string; model?: string; error?: string };
    if (!res.ok || !data.instruction) {
      throw new Error(data.error || `Server responded with ${res.status}`);
    }
    return { instruction: data.instruction, model: data.model || 'LLM' };
  }

  function handleAddAssets(added: GalleryAsset[]) {
    setCustomAssets((prev) => [...prev, ...added]);
  }

  function handleRemoveCustomAsset(assetId: string) {
    setCustomAssets((prev) => prev.filter((a) => a.id !== assetId));
    setReferenceIds((prev) => prev.filter((id) => id !== assetId));
  }

  function handleAssignFromGallery(slot: 0 | 1, assetId: string) {
    handleChangeReference(slot, assetId);
    setActiveTab('studio');
  }

  return (
    <div className="flex min-h-screen flex-col bg-[#F6F6F8] text-[#111114] transition-colors duration-150 dark:bg-[#0A0A0C] dark:text-[#F4F4F6]">
      <TopBar
        activeTab={activeTab}
        theme={theme}
        onSelectTab={setActiveTab}
        onToggleTheme={() => setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'))}
        onTriggerUpload={() => setActiveTab('gallery')}
        hiddenTabs={pinpointAvailable ? [] : ['eda']}
      />

      <main key={activeTab} className="flex-1 animate-fade-in">
        {activeTab === 'studio' && (
          <StudioView
            gallery={gallery}
            presets={PRESET_QUERIES}
            referenceIds={referenceIds}
            instruction={instruction}
            mode={mode}
            results={results}
            isLoading={isLoading}
            isUploadingRef={isUploadingRef}
            error={error}
            onChangeReference={handleChangeReference}
            onUploadReference={handleUploadReference}
            onChangeInstruction={setInstruction}
            onChangeMode={setMode}
            onApplyPreset={handleApplyPreset}
            onRunRetrieve={(overrides) => void executeRetrieval(overrides)}
            onImproveQuery={improveQuery}
            onInspectMatch={(match) => {
              setInspectedAsset(match.asset);
              setInspectedMatch(match);
            }}
            activeBenchmark={activeBenchmark}
            onClearBenchmark={() => setActiveBenchmark(null)}
            topKChoice={topKChoice}
            onChangeTopKChoice={setTopKChoice}
          />
        )}

        {activeTab === 'eda' && pinpointAvailable && (
          <EdaView
            gallery={gallery}
            onImportPinpointData={handleImportPinpointData}
            onTestQueryInStudio={handleTestPinpointQuery}
            onInspectAsset={(asset) => {
              setInspectedAsset(asset);
              setInspectedMatch(null);
            }}
          />
        )}

        {activeTab === 'gallery' && (
          <GalleryView
            gallery={gallery}
            referenceIds={referenceIds}
            onAddAssets={handleAddAssets}
            onRemoveCustomAsset={handleRemoveCustomAsset}
            onInspectAsset={(asset) => {
              setInspectedAsset(asset);
              setInspectedMatch(null);
            }}
            onAssignReference={handleAssignFromGallery}
          />
        )}

        {activeTab === 'benchmarks' && (
          <BenchmarksView
            gallery={gallery}
            queries={edaQueries}
            onTestInStudio={(q) => handleTestBenchmarkInStudio(q)}
            onInspectAsset={(asset) => {
              setInspectedAsset(asset);
              setInspectedMatch(null);
            }}
          />
        )}

        {activeTab === 'pipeline' && (
          <PipelineView gallery={gallery} />
        )}
      </main>

      <footer className="border-t border-[#E0E0E7] py-6 dark:border-[#24242C]">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-4 px-6 text-xs text-[#686875] dark:text-[#71717A]">
          <span>Photo Asset Finder · Composed Image Retrieval</span>
          <span>Retrieve · Rerank · Score Fusion</span>
        </div>
      </footer>

      <LightboxModal
        asset={inspectedAsset}
        match={inspectedMatch}
        referenceIds={referenceIds}
        onClose={() => {
          setInspectedAsset(null);
          setInspectedMatch(null);
        }}
        onAssignReference={(assetId, slot) => handleChangeReference(slot, assetId)}
      />
    </div>
  );
}

export default App;
