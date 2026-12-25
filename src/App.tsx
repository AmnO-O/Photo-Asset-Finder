import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { CURATED_GALLERY, EDA_BENCHMARK_QUERIES, PRESET_QUERIES } from './data/gallery';
import { extractImageAssetFromFile } from './utils/imageFeatures';
import {
  isOwnPhoto,
  isSketchOnly,
  originalUrl,
  readStored,
  writeStored,
  type PhotoActions,
} from './utils/photoActions';
import { addReference, MAX_REFERENCES, modeForQuery } from './core/references';
import {
  isShareable,
  makeSpaceAsset,
  parseUrl,
  queryKey,
  resolveAsset,
  searchUrl,
  viewUrl,
  type SearchQuery,
  type View,
} from './core/searchUrl';
import { BLANK_STEP, SKETCH_COLLECTION, textForSketch, type SketchStep } from './core/sketch';
import type { BenchmarkQuery, GalleryAsset, PresetQuery, RetrievalResponse } from './core/types';
import { TopBar, type ThemeMode } from './components/TopBar';
import { SearchView, type FinishedSearch } from './components/SearchView';
import { BrowseView, type BrowseSource } from './components/BrowseView';
import { EdaView } from './components/EdaView';
import { BenchmarksView } from './components/BenchmarksView';
import { PipelineView } from './components/PipelineView';
import { PhotoDetail, type DetailItem } from './components/PhotoDetail';
import { PhotoPicker, type SpaceGallery } from './components/PhotoPicker';
import { TopLayer } from './components/TopLayer';

/** The Space returns at most 50 matches, so always ask for all of them. */
const SEARCH_TOP_K = 50;
const MAX_RECENTS = 8;
const RECENTS_KEY = 'paf-recent';
const SAVED_KEY = 'paf-saved';

interface RunOptions {
  benchmark?: BenchmarkQuery | null;
  exampleLabel?: string;
  history?: 'push' | 'replace' | 'none';
  /** Move the page to the results. Off for searches the app starts itself. */
  scroll?: boolean;
  /** A search while the person draws: show the results, but keep it out of the history and the recent list. */
  live?: boolean;
}

/** The sketch that is being drawn, beside its results. */
interface Drawing {
  /** The other photos of the search, and the place that the sketch takes among them. */
  photos: GalleryAsset[];
  slot: number;
  step: SketchStep;
  text: string;
  /** The results from before, to go back to when nothing was drawn. */
  before: FinishedSearch | null;
}

type OpenDialog = { type: 'picker' } | null;

/** Storage keeps ids only; photos are rebuilt from them. */
function loadSaved(): GalleryAsset[] {
  const ids = readStored<unknown>(SAVED_KEY, []);
  if (!Array.isArray(ids)) return [];
  return ids.map((id) => resolveAsset(String(id))).filter((asset): asset is GalleryAsset => asset !== null);
}

function loadRecents(): SearchQuery[] {
  const stored = readStored<unknown>(RECENTS_KEY, []);
  if (!Array.isArray(stored)) return [];
  return (stored as Array<{ q?: unknown; photos?: unknown } | null>)
    .map((item) => ({
      instruction: String(item?.q ?? ''),
      references: (Array.isArray(item?.photos) ? item.photos : [])
        .map((id) => resolveAsset(String(id)))
        .filter((asset): asset is GalleryAsset => asset !== null),
    }))
    .filter((query) => modeForQuery(query.references.length, query.instruction) !== null);
}

export function App() {
  const [theme, setTheme] = useState<ThemeMode>(() =>
    document.documentElement.classList.contains('dark') ? 'dark' : 'light'
  );
  const [view, setView] = useState<View>(() => parseUrl(window.location.search).view);
  const [browseSource, setBrowseSource] = useState<BrowseSource>('all');

  // What the person is putting together now.
  const [references, setReferences] = useState<GalleryAsset[]>([]);
  const [instruction, setInstruction] = useState('');
  const [notice, setNotice] = useState<string | null>(null);
  const [isAddingPhoto, setIsAddingPhoto] = useState(false);

  // What the last finished search returned.
  const [shown, setShown] = useState<FinishedSearch | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [scrollSignal, setScrollSignal] = useState(0);

  const [customAssets, setCustomAssets] = useState<GalleryAsset[]>([]);
  const [saved, setSaved] = useState<GalleryAsset[]>(loadSaved);
  const [recents, setRecents] = useState<SearchQuery[]>(loadRecents);
  const [space, setSpace] = useState<SpaceGallery>({ status: 'idle', assets: [] });
  const [edaQueries, setEdaQueries] = useState<BenchmarkQuery[]>(EDA_BENCHMARK_QUERIES);
  const [pinpointAvailable, setPinpointAvailable] = useState<boolean | null>(null);

  const [dialog, setDialog] = useState<OpenDialog>(null);
  const [drawing, setDrawing] = useState<Drawing | null>(null);
  const [detail, setDetail] = useState<{ items: DetailItem[]; index: number; isResult: boolean } | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  const textRef = useRef<HTMLTextAreaElement>(null);
  const running = useRef<AbortController | null>(null);
  const finished = useRef(new Map<string, FinishedSearch>());
  const lastSearch = useRef({ url: '/', key: '' });
  /** The newest search from the sketch panel, one waiting place for the next, and whether one is running. */
  const live = useRef<{ result: FinishedSearch | null; next: SearchQuery | null; isRunning: boolean; turn: number }>({
    result: null,
    next: null,
    isRunning: false,
    turn: 0,
  });
  /** The marks behind each sketch photo, so it can be edited again. */
  const sketchSteps = useRef(new Map<string, SketchStep>());
  /** Set when a person starts a search; the results take it and scroll into view. */
  const wantsScroll = useRef(false);

  const gallery = useMemo(() => [...CURATED_GALLERY, ...customAssets], [customAssets]);
  const galleryById = useMemo(() => new Map(gallery.map((asset) => [asset.id, asset])), [gallery]);
  const uploads = useMemo(() => customAssets.filter(isOwnPhoto), [customAssets]);
  const samples = useMemo(() => gallery.filter((asset) => !isOwnPhoto(asset)), [gallery]);
  const savedIds = useMemo(() => new Set(saved.map((asset) => asset.id)), [saved]);
  const indexedIds = useMemo(
    () => (space.status === 'ready' ? new Set(space.assets.map((asset) => asset.id)) : null),
    [space]
  );

  useEffect(() => {
    document.documentElement.classList.toggle('dark', theme === 'dark');
    try {
      localStorage.setItem('paf-theme', theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  useEffect(() => {
    writeStored(SAVED_KEY, saved.map((asset) => asset.id));
  }, [saved]);

  useEffect(() => {
    // Searches with an own photo stay in this tab: the photo itself is not stored.
    const lasting = recents.filter((query) => query.references.every(isShareable));
    writeStored(
      RECENTS_KEY,
      lasting.map((query) => ({ q: query.instruction, photos: query.references.map((asset) => asset.id) }))
    );
  }, [recents]);

  useEffect(() => {
    if (!toast) return;
    const timer = window.setTimeout(() => setToast(null), 2500);
    return () => window.clearTimeout(timer);
  }, [toast]);

  const loadSpace = useCallback(async () => {
    setSpace((prev) => ({ ...prev, status: 'loading' }));
    try {
      const res = await fetch('/api/hf-gallery');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = (await res.json()) as { images: Array<{ id: string; url: string }> };
      setSpace({ status: 'ready', assets: data.images.map((image) => makeSpaceAsset(image.id, image.url)) });
    } catch {
      setSpace({ status: 'error', assets: [] });
    }
  }, []);

  // The list of searched photos is only needed for browsing, picking and scoring benchmarks.
  const needsSpace = view === 'browse' || dialog?.type === 'picker' || Boolean(shown?.benchmark);
  useEffect(() => {
    if (needsSpace && space.status === 'idle') void loadSpace();
  }, [needsSpace, space.status, loadSpace]);

  /** Close the drawing panel and drop the searches that it still wanted to make. */
  const stopDrawing = useCallback(() => {
    live.current.next = null;
    live.current.turn += 1;
    setDrawing(null);
  }, []);

  const runSearch = useCallback(async (query: SearchQuery, options: RunOptions = {}) => {
    const mode = modeForQuery(query.references.length, query.instruction);
    if (!mode) return;
    const benchmark = options.benchmark ?? null;
    const key = `${queryKey(query)}${benchmark?.queryId ?? ''}`;

    running.current?.abort();
    const controller = new AbortController();
    running.current = controller;

    setReferences(query.references);
    setInstruction(query.instruction);
    setNotice(null);
    setError(null);

    if (!options.live) {
      stopDrawing();
      setView('search');
    }
    const url = options.exampleLabel ? '/' : searchUrl(query);
    if (!options.live) lastSearch.current = { url, key };
    if (options.live) {
      // The address bar follows when the drawing is done.
    } else if (options.history === 'replace') window.history.replaceState({ key }, '', url);
    else if (options.history !== 'none') window.history.pushState({ key }, '', url);
    if (options.scroll !== false && !options.live) {
      wantsScroll.current = true;
      setScrollSignal((prev) => prev + 1);
    }

    /** Show a result, and remember the search when a person asked for it. */
    function finish(search: FinishedSearch) {
      setShown(search);
      if (options.live) {
        live.current.result = search;
        return;
      }
      finished.current.set(key, search);
      if (search.benchmark || search.exampleLabel) return;
      setRecents((prev) => [query, ...prev.filter((item) => queryKey(item) !== queryKey(query))].slice(0, MAX_RECENTS));
    }

    const liveResult = live.current.result;
    const known = finished.current.get(key) ?? (liveResult?.key === key ? liveResult : undefined);
    if (known) {
      finish({ ...known, exampleLabel: options.exampleLabel });
      setIsLoading(false);
      return;
    }

    setIsLoading(true);
    try {
      // Fine-tuned BGE-VL behind the Hugging Face Space. No local fallback on error.
      const res = await fetch('/api/hf-retrieve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          referenceIds: query.references.map((asset) => asset.id),
          instruction: isSketchOnly(query.references) ? textForSketch(query.instruction) : query.instruction,
          mode,
          topK: SEARCH_TOP_K,
          customAssets: query.references,
        }),
        signal: controller.signal,
      });
      // Proxies and body-size errors answer with HTML, not JSON.
      const data = (await res.json().catch(() => null)) as (RetrievalResponse & { error?: string }) | null;
      if (controller.signal.aborted) return;
      if (!res.ok || !data) throw new Error(data?.error || `The server answered with an error (${res.status}).`);

      finish({ ...query, key, benchmark, response: data, exampleLabel: options.exampleLabel });
    } catch (err) {
      if (controller.signal.aborted) return;
      setShown(null);
      setError(err instanceof TypeError ? 'The server could not be reached. Check your connection.' : (err as Error).message);
    } finally {
      if (running.current === controller) {
        running.current = null;
        setIsLoading(false);
      }
    }
  }, [stopDrawing]);

  /** Search while drawing. Strokes can be faster than the model, so only the newest drawing waits for its turn. */
  const searchLive = useCallback(
    async (query: SearchQuery) => {
      const state = live.current;
      state.next = query;
      if (state.isRunning) return;
      state.isRunning = true;
      while (state.next) {
        const next: SearchQuery = state.next;
        state.next = null;
        await runSearch(next, { live: true });
      }
      state.isRunning = false;
    },
    [runSearch]
  );

  function cancelSearch() {
    live.current.next = null;
    running.current?.abort();
    running.current = null;
    setIsLoading(false);
  }

  /** Make the page match the address bar: on first load and on Back or Forward. */
  const applyLocation = useCallback(
    (isFirstLoad: boolean) => {
      const target = parseUrl(window.location.search);
      setView(target.view);
      setDialog(null);
      stopDrawing();
      setDetail(null);
      if (target.view !== 'search') return;

      const key = (window.history.state as { key?: string } | null)?.key;
      // Coming back from another tab must not throw away what the person was typing.
      if (!isFirstLoad && key !== undefined && key === lastSearch.current.key) return;

      const known = key === undefined ? undefined : finished.current.get(key);
      if (known) {
        running.current?.abort();
        running.current = null;
        lastSearch.current = { url: window.location.pathname + window.location.search, key: known.key };
        setIsLoading(false);
        setError(null);
        setNotice(null);
        setReferences(known.references);
        setInstruction(known.instruction);
        setShown(known);
        return;
      }

      if (target.usedOwnPhoto) {
        setReferences(target.references);
        setInstruction(target.instruction);
        setShown(null);
        setNotice('This search used your own photo, which is not kept in the link. Add the photo again to repeat it.');
        return;
      }
      if (modeForQuery(target.references.length, target.instruction)) {
        void runSearch(
          { references: target.references, instruction: target.instruction },
          { history: 'replace', scroll: false }
        );
        return;
      }
      if (isFirstLoad) {
        const preset = PRESET_QUERIES[0];
        const photos = preset.referenceIds.map(resolveAsset).filter((asset): asset is GalleryAsset => asset !== null);
        void runSearch(
          { references: photos, instruction: preset.instruction },
          { exampleLabel: preset.label, history: 'replace', scroll: false }
        );
        return;
      }
      setReferences([]);
      setInstruction('');
      setShown(null);
      setError(null);
    },
    [runSearch, stopDrawing]
  );

  useEffect(() => {
    applyLocation(true);
    const handlePopState = () => applyLocation(false);
    window.addEventListener('popstate', handlePopState);
    return () => window.removeEventListener('popstate', handlePopState);
  }, [applyLocation]);

  const navigate = useCallback(
    (next: View) => {
      if (next !== view) {
        const url = next === 'search' ? lastSearch.current.url : viewUrl(next);
        window.history.pushState({ key: lastSearch.current.key }, '', url);
        setView(next);
      }
      window.scrollTo({ top: 0 });
    },
    [view]
  );

  // Hide the dataset explorer when the licensed files are not on the server.
  useEffect(() => {
    let cancelled = false;
    fetch('/api/health')
      .then((res) => (res.ok ? res.json() : null))
      .then((data: { ok?: boolean; pinpointData?: boolean } | null) => {
        if (!cancelled) setPinpointAvailable(Boolean(data?.ok && data.pinpointData));
      })
      .catch(() => {
        if (!cancelled) setPinpointAvailable(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  /** The next step after adding a photo is the text. Do not pop up a phone keyboard for it. */
  function focusText() {
    if (!window.matchMedia('(hover: hover)').matches) return;
    window.setTimeout(() => textRef.current?.focus({ preventScroll: true }), 0);
  }

  function applyToSearch(update: (prev: GalleryAsset[]) => GalleryAsset[]) {
    setReferences(update);
    setNotice(null);
    setDialog(null);
    stopDrawing();
    navigate('search');
    focusText();
  }

  const addPhotos = useCallback(
    async (files: File[]) => {
      const images = files.filter((file) => file.type.startsWith('image/'));
      setDialog(null);
      stopDrawing();
      navigate('search');
      if (images.length === 0) {
        setNotice('That file is not a photo. Use a PNG, JPG or WebP image.');
        return;
      }
      setIsAddingPhoto(true);
      try {
        const added = await Promise.all(images.slice(0, MAX_REFERENCES).map(extractImageAssetFromFile));
        setCustomAssets((prev) => [...prev, ...added]);
        setReferences((prev) => added.reduce(addReference, prev));
        setNotice(images.length > MAX_REFERENCES ? 'A search can use two photos, so only the first two were added.' : null);
      } catch {
        setNotice('This photo could not be read. Try a PNG, JPG or WebP image.');
      } finally {
        setIsAddingPhoto(false);
      }
    },
    [navigate, stopDrawing]
  );

  // Drop or paste a photo anywhere on the Search and Browse pages.
  const acceptsPhotos = view === 'search' || view === 'browse';
  const [isDragging, setIsDragging] = useState(false);
  useEffect(() => {
    if (!acceptsPhotos) return;
    const hasFiles = (event: DragEvent) => Boolean(event.dataTransfer?.types.includes('Files'));
    function handleDragOver(event: DragEvent) {
      if (!hasFiles(event)) return;
      event.preventDefault();
      setIsDragging(true);
    }
    function handleDragLeave(event: DragEvent) {
      if (event.relatedTarget === null) setIsDragging(false);
    }
    function handleDrop(event: DragEvent) {
      if (!hasFiles(event)) return;
      event.preventDefault();
      setIsDragging(false);
      void addPhotos(Array.from(event.dataTransfer?.files ?? []));
    }
    function handlePaste(event: ClipboardEvent) {
      const files = Array.from(event.clipboardData?.files ?? []);
      if (files.length === 0) return;
      event.preventDefault();
      void addPhotos(files);
    }
    window.addEventListener('dragover', handleDragOver);
    window.addEventListener('dragleave', handleDragLeave);
    window.addEventListener('drop', handleDrop);
    window.addEventListener('paste', handlePaste);
    return () => {
      window.removeEventListener('dragover', handleDragOver);
      window.removeEventListener('dragleave', handleDragLeave);
      window.removeEventListener('drop', handleDrop);
      window.removeEventListener('paste', handlePaste);
      setIsDragging(false);
    };
  }, [acceptsPhotos, addPhotos]);

  /** Open the drawing panel, for a new sketch or to change one that is already in the search. */
  function startDrawing(editedId?: string) {
    cancelSearch();
    const edited = references.findIndex((asset) => asset.id === editedId);
    const isNew = edited < 0;
    setDialog(null);
    setNotice(null);
    setError(null);
    setDrawing({
      photos: references,
      slot: isNew ? Math.min(references.length, MAX_REFERENCES - 1) : edited,
      step: (editedId && sketchSteps.current.get(editedId)) || BLANK_STEP,
      text: instruction,
      before: shown,
    });
    if (isNew) setShown(null);
  }

  /** The search that the drawing panel asks for: its sketch, the other photo and the words. */
  async function sketchQuery(panel: Drawing, file: File, step: SketchStep, text: string): Promise<SearchQuery> {
    // The same drawing with other words, or after an undo back to the start, keeps its photo.
    const known = [...references, ...panel.photos].find((asset) => sketchSteps.current.get(asset.id) === step);
    const drawn = known ?? (await extractImageAssetFromFile(file));
    const sketch: GalleryAsset = { ...drawn, title: 'Your sketch', collection: SKETCH_COLLECTION };
    sketchSteps.current.set(sketch.id, step);
    const photos = [...panel.photos];
    photos[panel.slot] = sketch;
    return { references: photos, instruction: text };
  }

  /** Search after every stroke. The file is null when the canvas is blank. */
  async function handleSketchChange(file: File | null, step: SketchStep, text: string) {
    if (!drawing) return;
    const turn = ++live.current.turn;
    setDrawing({ ...drawing, step, text });
    if (!file) {
      cancelSearch();
      setReferences(drawing.photos.filter((_, index) => index !== drawing.slot));
      setInstruction(text);
      setError(null);
      setShown(null);
      return;
    }
    try {
      const query = await sketchQuery(drawing, file, step, text);
      if (turn === live.current.turn) void searchLive(query);
    } catch {
      setNotice('The sketch could not be read. Please draw it again.');
    }
  }

  /** Close the panel. The drawing becomes one of the photos of a normal search. */
  async function finishDrawing(file: File | null, step: SketchStep, text: string) {
    if (!drawing) return;
    live.current.turn += 1;
    if (!file) {
      cancelSearch();
      setReferences(drawing.photos.filter((_, index) => index !== drawing.slot));
      setInstruction(text);
      setError(null);
      setShown(drawing.before);
      stopDrawing();
      return;
    }
    try {
      const query = await sketchQuery(drawing, file, step, text);
      // Done without a change is not a new search, so it gets no new step in the browser history.
      const isSame = queryKey(query) === lastSearch.current.key;
      void runSearch(query, { scroll: false, history: isSame ? 'none' : 'push' });
    } catch {
      stopDrawing();
      setNotice('The sketch could not be read. Please draw it again.');
    }
  }

  function clearSearch() {
    cancelSearch();
    setReferences([]);
    setInstruction('');
    setNotice(null);
    setError(null);
    setShown(null);
    if (window.location.search) window.history.pushState({ key: '' }, '', '/');
    lastSearch.current = { url: '/', key: '' };
    focusText();
  }

  /** Optional helper: rewrite the text with a free LLM. The ranking still comes from BGE-VL. */
  async function improveQuery(text: string): Promise<string> {
    // A sketch says what to find; a photo is something to change.
    const mode = isSketchOnly(references) ? 'sketch' : (modeForQuery(references.length, text) ?? 'text');
    const res = await fetch('/api/improve-query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ instruction: text, mode }),
    });
    const data = (await res.json().catch(() => ({}))) as { instruction?: string; error?: string };
    if (!res.ok || !data.instruction) throw new Error(data.error || `The server answered with an error (${res.status}).`);
    return data.instruction;
  }

  async function copyLink(asset: GalleryAsset) {
    try {
      await navigator.clipboard.writeText(originalUrl(asset) ?? '');
      setToast('Link copied');
    } catch {
      setToast('Your browser blocked copying. Use Original instead.');
    }
  }

  const actions: PhotoActions = {
    isSaved: (asset) => savedIds.has(asset.id),
    onToggleSave: (asset) => {
      const wasSaved = savedIds.has(asset.id);
      setSaved((prev) => (wasSaved ? prev.filter((item) => item.id !== asset.id) : [asset, ...prev]));
      setToast(wasSaved ? 'Removed from saved' : 'Saved. Find it under Browse.');
    },
    onCopyLink: (asset) => void copyLink(asset),
    onMoreLikeThis: (asset) => void runSearch({ references: [asset], instruction: '' }),
    onDescribeChange: (asset) => {
      setInstruction('');
      applyToSearch(() => [asset]);
    },
    onAddToSearch: (asset) => applyToSearch((prev) => addReference(prev, asset)),
  };

  function runPreset(preset: PresetQuery) {
    const photos = preset.referenceIds.map(resolveAsset).filter((asset): asset is GalleryAsset => asset !== null);
    void runSearch({ references: photos, instruction: preset.instruction });
  }

  const addAssets = useCallback((assets: GalleryAsset[]) => {
    setCustomAssets((prev) => {
      const known = new Set([...CURATED_GALLERY, ...prev].map((asset) => asset.id));
      const fresh = assets.filter((asset) => !known.has(asset.id));
      return fresh.length > 0 ? [...prev, ...fresh] : prev;
    });
  }, []);

  const handleImportPinpointData = useCallback(
    (queries: BenchmarkQuery[], assets: GalleryAsset[]) => {
      addAssets(assets);
      if (queries.length === 0) return;
      setEdaQueries((prev) => Array.from(new Map([...prev, ...queries].map((query) => [query.queryId, query])).values()));
    },
    [addAssets]
  );

  const testBenchmark = useCallback(
    (query: BenchmarkQuery, extraAssets: GalleryAsset[] = []) => {
      addAssets(extraAssets);
      const byId = new Map([...extraAssets, ...gallery].map((asset) => [asset.id, asset]));
      const photos = query.referenceIds
        .slice(0, MAX_REFERENCES)
        .map((id) => byId.get(id))
        .filter((asset): asset is GalleryAsset => asset !== undefined);
      void runSearch({ references: photos, instruction: query.instruction }, { benchmark: query });
    },
    [addAssets, gallery, runSearch]
  );

  function inspectOne(asset: GalleryAsset) {
    setDetail({ items: [{ asset }], index: 0, isResult: false });
  }

  return (
    <div className="flex min-h-screen flex-col bg-page text-ink">
      <TopBar
        view={view}
        theme={theme}
        showDataset={pinpointAvailable === true}
        onNavigate={navigate}
        onToggleTheme={() => setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'))}
      />

      <main key={view} className="flex-1 animate-fade-in">
        {view === 'search' && (
          <SearchView
            composer={{
              references,
              instruction,
              isLoading,
              isAddingPhoto,
              notice,
              textRef,
              onChangeInstruction: setInstruction,
              onAddPhoto: () => setDialog({ type: 'picker' }),
              onRemovePhoto: (id) => setReferences((prev) => prev.filter((asset) => asset.id !== id)),
              onEditSketch: (asset) => startDrawing(asset.id),
              onSearch: () => void (drawing ? searchLive : runSearch)({ references, instruction }),
              onCancel: cancelSearch,
              onClear: clearSearch,
              onImproveQuery: improveQuery,
            }}
            sketch={
              drawing && {
                initialStep: drawing.step,
                initialText: drawing.text,
                otherPhoto: drawing.photos.find((_, index) => index !== drawing.slot),
                guesses: shown?.response.guesses ?? [],
                onChange: (file, step, text) => void handleSketchChange(file, step, text),
                onDone: (file, step, text) => void finishDrawing(file, step, text),
              }
            }
            shown={shown}
            error={error}
            scrollSignal={scrollSignal}
            wantsScroll={wantsScroll}
            presets={PRESET_QUERIES}
            samples={galleryById}
            recents={recents}
            actions={actions}
            indexedIds={indexedIds}
            onRunPreset={runPreset}
            onRunRecent={(recent) => void runSearch(recent)}
            onClearRecents={() => setRecents([])}
            onInspectResult={(matches, index) =>
              setDetail({
                items: matches.map((match) => ({ asset: match.asset, score: match.fusedScore })),
                index,
                isResult: true,
              })
            }
            onInspectAsset={inspectOne}
            onClearBenchmark={() => setShown((prev) => prev && { ...prev, benchmark: null })}
          />
        )}

        {view === 'browse' && (
          <BrowseView
            source={browseSource}
            onChangeSource={setBrowseSource}
            space={space}
            samples={samples}
            uploads={uploads}
            saved={saved}
            actions={actions}
            onRetrySpace={() => void loadSpace()}
            onAddPhotos={(files) => void addPhotos(files)}
            onAddAssets={addAssets}
            onRemoveUpload={(id) => {
              setCustomAssets((prev) => prev.filter((asset) => asset.id !== id));
              setReferences((prev) => prev.filter((asset) => asset.id !== id));
            }}
            onInspect={(assets, index) => setDetail({ items: assets.map((asset) => ({ asset })), index, isResult: false })}
          />
        )}

        {view === 'eda' &&
          (pinpointAvailable ? (
            <EdaView
              gallery={gallery}
              onImportPinpointData={handleImportPinpointData}
              onTestQueryInStudio={testBenchmark}
              onInspectAsset={inspectOne}
            />
          ) : (
            pinpointAvailable === false && (
              <p className="px-6 py-20 text-center text-sm text-muted">The PinPoint dataset files are not on this server.</p>
            )
          ))}

        {view === 'benchmarks' && (
          <BenchmarksView
            gallery={gallery}
            queries={edaQueries}
            onTestInStudio={(query) => testBenchmark(query)}
            onInspectAsset={inspectOne}
          />
        )}

        {view === 'pipeline' && <PipelineView gallery={gallery} />}
      </main>

      <footer className="border-t border-line py-6">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-x-6 gap-y-1 px-4 text-xs text-muted md:px-6">
          <span>Photo Asset Finder searches photos from the PinPoint dataset.</span>
          <span>Photos belong to their owners.</span>
        </div>
      </footer>

      {dialog?.type === 'picker' && (
        <PhotoPicker
          space={space}
          samples={samples}
          saved={saved}
          uploads={uploads}
          selectedIds={references.map((asset) => asset.id)}
          onRetrySpace={() => void loadSpace()}
          onPick={(asset) => applyToSearch((prev) => addReference(prev, asset))}
          onUpload={(files) => void addPhotos(files)}
          onDraw={() => startDrawing()}
          onClose={() => setDialog(null)}
        />
      )}
      {detail && (
        <PhotoDetail
          items={detail.items}
          index={detail.index}
          isResult={detail.isResult}
          canAddToSearch={references.length === 1 && references[0].id !== detail.items[detail.index].asset.id}
          actions={actions}
          onChangeIndex={(index) => setDetail((prev) => prev && { ...prev, index })}
          onClose={() => setDetail(null)}
        />
      )}

      {isDragging && (
        <TopLayer className="inset-3 m-0 rounded-2xl border-2! border-dashed border-accent bg-page/90! text-xl font-semibold text-ink">
          Drop your photo to search with it
        </TopLayer>
      )}
      {toast && (
        <TopLayer key={toast} className="inset-x-4 top-auto bottom-6 m-0 bg-transparent">
          <span className="animate-fade-in rounded-lg bg-ink px-4 py-2.5 text-sm font-medium text-page shadow-lg">{toast}</span>
        </TopLayer>
      )}
    </div>
  );
}

export default App;
