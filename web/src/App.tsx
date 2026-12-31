import { useCallback, useEffect, useRef, useState } from "react";
import { Download, Aperture, Search, Images, Loader2, Palette, Settings as SettingsIcon } from "lucide-react";
import { useBridge } from "./components/Companion";
import { Rangefinder } from "./components/Rangefinder";
import { ScanForm } from "./components/ScanForm";
import { StyleStudio } from "./components/StyleStudio";
import { RunCard } from "./components/RunCard";
import { RunDetailDialog } from "./components/RunDetailDialog";
import { ReviewView } from "./components/review/ReviewView";
import { SettingsDialog } from "./components/SettingsDialog";
import { LanguageToggle } from "./components/LanguageToggle";
import { ThemeToggle } from "./components/ThemeToggle";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { FadeUp } from "./components/Motion";
import { Button } from "./components/ui/button";
import { Toaster } from "./components/ui/sonner";
import { api } from "./lib/api";
import type { ProgressEvent, RunProgress, RunRecord, VlmSettings } from "./lib/types";
import { I18nContext, LANG_STORAGE_KEY, messages, useM, type Lang } from "./lib/i18n";
import { decisionStore } from "./lib/decisionsStore";
import { fireScanCompleteNotification } from "./lib/notifyStore";
import { syncTokenCookie } from "./lib/tokenStore";
import { ShortcutsDialog, useShortcutsHotkey } from "./components/ShortcutsDialog";
import { loadTags, removeTags, saveTags } from "./lib/tagsStore";
import type { PhotoTag } from "./lib/types";
import { loadVlmSettings } from "./lib/vlmStore";

export default function App() {
  const [lang, setLangState] = useState<Lang>(() => {
    const stored = localStorage.getItem(LANG_STORAGE_KEY) as Lang | null;
    if (stored === "en" || stored === "zh") return stored;
    return navigator.language?.toLowerCase().startsWith("zh") ? "zh" : "en";
  });
  const setLang = useCallback((l: Lang) => {
    setLangState(l);
    localStorage.setItem(LANG_STORAGE_KEY, l);
  }, []);
  const m = messages[lang];

  const [vlmSettings, setVlmSettings] = useState<VlmSettings>(() =>
    loadVlmSettings()
  );
  const [settingsOpen, setSettingsOpen] = useState(false);
  // Top-level tool: culling (scan runs) or style extraction. Independent —
  // style extraction doesn't need a scan. Remembered per browser.
  const bridge = useBridge();
  const [search, setSearch] = useState("");
  const [status, setStatus] = useState("all");
  const [mode, setModeState] = useState<AppMode>(loadMode);
  const setMode = (next: AppMode) => {
    setModeState(next);
    try {
      localStorage.setItem(MODE_STORAGE_KEY, next);
    } catch {
      /* storage unavailable: just don't remember */
    }
  };
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [version, setVersion] = useState<string | null>(null);
  // SSE health. We light up the banner the first time a stream errors
  // without a prior `done` event (i.e. probably a network blip rather
  // than a normal completion close), then dim it once a refresh succeeds.
  // No per-run state — the banner is global because the user only cares
  // whether *something* is currently flaky.
  const [sseHealth, setSseHealth] = useState<"ok" | "reconnecting">("ok");

  const [runs, setRuns] = useState<RunRecord[]>([]);
  const [progress, setProgress] = useState<Map<string, RunProgress>>(new Map());
  // User flags/notes per photo, keyed by run — lazily hydrated from
  // localStorage, persisted with a debounce.
  const [tags, setTags] = useState<Map<string, Map<string, PhotoTag>>>(new Map());
  const [detailRunId, setDetailRunId] = useState<string | null>(null);
  // The review page, addressable as #/review/<run>[/<group>] so a reload or
  // a shared link lands on the same group, and Back leaves the page.
  const [review, setReview] = useState<ReviewRoute | null>(parseReviewHash);
  useEffect(() => {
    const sync = () => setReview(parseReviewHash());
    window.addEventListener("popstate", sync);
    window.addEventListener("hashchange", sync);
    return () => {
      window.removeEventListener("popstate", sync);
      window.removeEventListener("hashchange", sync);
    };
  }, []);
  const routeReview = useCallback((next: ReviewRoute | null, push = false) => {
    const url = next
      ? `#/review/${next.runId}${next.group !== null ? `/${next.group}` : ""}`
      : window.location.pathname + window.location.search;
    if (push) window.history.pushState(null, "", url);
    else window.history.replaceState(null, "", url);
    setReview(next);
  }, []);
  // Per-run EventSource — lets us close all live SSE streams on unmount or
  // when the run finishes. Replaces the previous 600ms polling loop.
  const sseRef = useRef<Map<string, EventSource>>(new Map());

  const refreshRun = useCallback(async (runId: string): Promise<RunRecord | null> => {
    try {
      const r = await api.getRun(runId);
      setRuns((prev) => {
        const i = prev.findIndex((x) => x.id === runId);
        if (i === -1) return [r, ...prev];
        const out = [...prev];
        out[i] = r;
        return out;
      });
      return r;
    } catch (e) {
      console.error("refresh run", runId, e);
      return null;
    }
  }, []);

  // Snapshot the language messages so the SSE handler closure can read
  // them without re-subscribing every render. Re-subscribing on language
  // change is undesirable (the EventSource would be torn down + replayed
  // for every active scan) and notification text doesn't need real-time
  // language tracking — it's read once, at the moment the run finishes.
  const messagesRef = useRef(m);
  useEffect(() => {
    messagesRef.current = m;
  }, [m]);

  const subscribeProgress = useCallback(
    (runId: string) => {
      if (sseRef.current.has(runId)) return;
      // EventSource follows current-origin; works against the same axum host
      // that serves the app. Cookies/CORS not in play because same-origin.
      const es = new EventSource(`/api/runs/${runId}/events`);
      sseRef.current.set(runId, es);

      // Whether we've seen the terminal `done` event on this stream. Used
      // to distinguish "server closed normally" from "actual network
      // failure" in the error handler below, since EventSource exposes
      // both as the same `error` event.
      let sawDone = false;

      const cleanup = () => {
        es.close();
        sseRef.current.delete(runId);
        setProgress((prev) => {
          if (!prev.has(runId)) return prev;
          const next = new Map(prev);
          next.delete(runId);
          return next;
        });
      };

      es.addEventListener("progress", (raw) => {
        let ev: ProgressEvent;
        try {
          ev = JSON.parse((raw as MessageEvent).data);
        } catch {
          return;
        }
        if (ev.kind === "stage") {
          setProgress((prev) => {
            const next = new Map(prev);
            next.set(runId, { stage: ev.stage, done: 0, total: ev.total });
            return next;
          });
        } else if (ev.kind === "tick") {
          setProgress((prev) => {
            const next = new Map(prev);
            const cur = next.get(runId);
            next.set(runId, {
              stage: ev.stage,
              done: ev.done,
              total: cur?.stage === ev.stage ? cur.total : 0,
            });
            return next;
          });
        } else if (ev.kind === "finish") {
          // Don't clear — keep the bar full until the next stage starts.
        } else if (ev.kind === "done") {
          // Terminal: refresh the full record, then close.
          sawDone = true;
          refreshRun(runId).then((rec) => {
            // Fire an OS notification when the user has opted in. Skipped on
            // failure (`ev.ok === false`) and when the page is visible —
            // the existing UI already tells you the scan is done.
            const visible =
              typeof document !== "undefined" && document.visibilityState === "visible";
            if (ev.ok && !visible && rec) {
              const runCard = messagesRef.current.runCard;
              const body = rec.report
                ? runCard.notifyCompleteBody(rec.report.photo_count)
                : runCard.notifyCompleteFallback;
              fireScanCompleteNotification(body);
            }
          }).finally(cleanup);
        }
      });

      es.addEventListener("error", () => {
        if (sawDone) {
          // Normal close after a `done` event — no UX signal needed.
          refreshRun(runId).finally(cleanup);
          return;
        }
        // Pre-`done` error means the stream dropped while the run was
        // still in flight. Surface a reconnecting banner so the user
        // doesn't think we're hung, then poll the run record until it
        // reports a terminal state — that's a cheap reconnect-equivalent
        // that doesn't require resubscribing to SSE just to keep the UI
        // honest. Backoff caps at 30s.
        setSseHealth("reconnecting");
        cleanup();
        let delay = 3_000;
        const poll = () => {
          refreshRun(runId)
            .then((rec) => {
              if (!rec) return;
              if (rec.status.state === "running") {
                delay = Math.min(delay * 2, 30_000);
                setTimeout(poll, delay);
              } else {
                setSseHealth("ok");
              }
            })
            .catch(() => {
              delay = Math.min(delay * 2, 30_000);
              setTimeout(poll, delay);
            });
        };
        setTimeout(poll, delay);
      });
    },
    [refreshRun]
  );

  // On unmount, close every active SSE stream.
  useEffect(() => {
    return () => {
      for (const es of sseRef.current.values()) es.close();
      sseRef.current.clear();
    };
  }, []);

  // Mirror the stored token into a cookie so header-less requests (<img>
  // thumbs, EventSource) authenticate too. Runs before the first fetch.
  useEffect(() => {
    syncTokenCookie();
  }, []);

  useShortcutsHotkey(useCallback(() => setShortcutsOpen(true), []));

  // Fetch server version once. Best-effort — old servers without /api/info
  // won't surface anything.
  useEffect(() => {
    api
      .info()
      .then((i) => setVersion(i.version))
      .catch(() => {
        /* silently ignore — UI just won't show the version */
      });
  }, []);

  useEffect(() => {
    (async () => {
      try {
        const list = await api.listRuns();
        list.sort((a, b) => a.id.localeCompare(b.id));
        const full = await Promise.all(list.map((r) => api.getRun(r.id)));
        setRuns(full);
        for (const r of full) {
          if (r.status.state === "running") subscribeProgress(r.id);
        }
      } catch (e) {
        console.error("initial run load", e);
      }
    })();
  }, [subscribeProgress]);

  function handleScanStarted(runId: string, summary: string) {
    setSearch("");
    setStatus("all");
    const placeholder: RunRecord = {
      id: runId,
      root: summary,
      output: "",
      in_place: true,
      status: { state: "running" },
      report: null,
      html_report: null,
      composition_picks: [],
      explanations: {},
    };
    setRuns((prev) => [placeholder, ...prev]);
    subscribeProgress(runId);
  }

  function getTags(runId: string): Map<string, PhotoTag> {
    const inMem = tags.get(runId);
    if (inMem) return inMem;
    const persisted = loadTags(runId);
    if (persisted.size > 0) {
      setTags((prev) => {
        if (prev.has(runId)) return prev;
        const next = new Map(prev);
        next.set(runId, persisted);
        return next;
      });
    }
    return persisted;
  }

  function setPhotoTag(runId: string, photoId: string, tag: PhotoTag) {
    setTags((prev) => {
      const next = new Map(prev);
      const m = new Map(next.get(runId) ?? loadTags(runId));
      if (tag.flag || tag.note?.trim()) m.set(photoId, tag);
      else m.delete(photoId);
      next.set(runId, m);
      saveTags(runId, m);
      return next;
    });
  }

  const detailRun = detailRunId ? runs.find((r) => r.id === detailRunId) ?? null : null;
  const reviewRun = review ? runs.find((r) => r.id === review.runId) ?? null : null;

  function openReview(runId: string, group: number | null) {
    setDetailRunId(null);
    routeReview({ runId, group }, true);
  }

  function exitReview() {
    const runId = review?.runId ?? null;
    routeReview(null);
    if (runId) setDetailRunId(runId);
  }

  const host = window as Window & { photoPickDesktop?: boolean; ipc?: { postMessage: (message: string) => void } };
  const hasRuns = runs.length > 0;
  const zh = lang === "zh";
  const visibleRuns = runs.filter(r =>
    (status === "all" || r.status.state === status) &&
    (r.root + " " + r.id).toLowerCase().includes(search.trim().toLowerCase())
  );

  return (
    <I18nContext.Provider value={{ lang, setLang, m }}>
      <div className="app-shell min-h-screen relative">
        {sseHealth === "reconnecting" && (
          <div
            role="status"
            aria-live="polite"
            className="fixed top-0 inset-x-0 z-50 flex justify-center pointer-events-none"
          >
            <div className="mt-2 rounded-full bg-amber-500/95 text-white text-xs font-medium px-3 py-1 shadow-md pointer-events-auto">
              {m.common.sseReconnecting ?? "Connection lost — reconnecting…"}
            </div>
          </div>
        )}
        <header className="studio-nav">
          <div className="studio-bar">
            <div className="flex items-center gap-2 font-semibold text-xl tracking-tight">
              <Aperture className="size-8 text-primary" /> PhotoPick
            </div>
            <ModeSwitch mode={mode} onChange={setMode} />
            <div className="flex items-center gap-1 ml-auto">
              {version && <span className="hidden md:inline text-xs text-muted-foreground font-mono mr-3">v{version}</span>}
              {host.photoPickDesktop && <Button data-update variant="ghost" size="sm"
                title={zh ? "检查更新" : "Check for updates"}
                onClick={() => host.ipc?.postMessage("check-update")}>
                <Download className="size-4" /><span className="hidden lg:inline">{zh ? "检查更新" : "Check for updates"}</span>
              </Button>}
              <ThemeToggle />
              <Button variant="ghost" size="sm" onClick={() => setSettingsOpen(true)}
                className="text-muted-foreground hover:text-foreground" aria-label={m.common.settings}>
                <SettingsIcon className="size-4" />
              </Button>
              <LanguageToggle />
            </div>
          </div>
        </header>
        <main className="studio-main">
          {mode === "style" ? <StyleStudio /> : (
            <>
              <section className={hasRuns ? "shoot compact" : "shoot"}>
                <Rangefinder />
                <div className="bridge-indicator" data-online={!!bridge?.online} title="mcp --kagura">
                  {bridge?.online ? (zh ? "神乐在线" : "Kagura online") : (zh ? "神乐未连接" : "Kagura offline")}
                </div>
                <div className="shoot-copy">
                  <div className="eyebrow">{zh ? "★　放课后摄影部" : "★　PHOTO CLUB"}</div>
                  <h1>{zh ? "今天拍了什么？" : "What did you shoot?"}</h1>
                  {!hasRuns && <p>{zh ? "选个文件夹，一起挑出喜欢的照片吧！" :
                    "Choose a folder or individual photos. Group bursts and compare sharpness locally."}</p>}
                  <ScanForm onScanStarted={handleScanStarted} compact={hasRuns} />
                </div>
              </section>
              {!hasRuns ? (
                <div className="workflow">
                  {(zh ? [
                    ["放进照片", "支持 JPEG 和 RAW，可直接粘贴本地路径。"],
                    ["挑挑看", "连拍和相似构图会自动分组，喜欢哪张由你定。"],
                    ["带走精选", "扫描不会改动原片。确认后再导出或移入回收站。"]
                  ] : [
                    ["Import originals", "Browse JPEG and RAW files or paste a local path."],
                    ["Review picks", "Compare similar frames in each burst and refine your selection."],
                    ["Export keepers", "Scanning leaves originals intact. Export or discard after review."]
                  ]).map(([title, hint], i) => (
                    <div key={title}><span>0{i + 1}</span><h2>{title}</h2><p>{hint}</p></div>
                  ))}
                </div>
              ) : <>
                <div className="flex flex-wrap items-center gap-3 mt-8 mb-4">
                  <h2 className="mr-auto text-lg font-semibold">{m.common.runsSection}
                    <span className="text-muted-foreground ml-2 text-sm tabular-nums">{visibleRuns.length} / {runs.length}</span>
                  </h2>
                  <label className="flex items-center border bg-card rounded-lg h-9 px-3 gap-2 focus-within:border-primary">
                    <Search className="size-4 text-muted-foreground" />
                    <input type="search" className="w-40 outline-none text-sm bg-transparent" value={search}
                      placeholder={zh ? "搜索目录或任务 ID" : "Folder or task ID"} onChange={e => setSearch(e.target.value)} />
                  </label>
                  <select className="text-sm bg-card border h-9 rounded-lg px-2" value={status}
                    aria-label={zh ? "任务状态" : "Task status"} onChange={e => setStatus(e.target.value)}>
                    <option value="all">{zh ? "全部状态" : "All states"}</option>
                    <option value="running">{zh ? "进行中" : "Running"}</option>
                    <option value="completed">{zh ? "已完成" : "Completed"}</option>
                    <option value="failed">{zh ? "失败" : "Failed"}</option>
                    <option value="cancelled">{zh ? "已取消" : "Cancelled"}</option>
                  </select>
                </div>
                {!visibleRuns.length && <Button variant="outline" onClick={() => {setSearch(""); setStatus("all");}}>
                  {zh ? "没有匹配的任务，清除筛选" : "No matches · Clear filters"}
                </Button>}
                <div className="space-y-4">
                  {visibleRuns.map((r, i) => (
                    <FadeUp key={r.id} delay={Math.min(i, 6) * 0.04}>
                      <ErrorBoundary resetKey={r.status.state}>
                        <RunCard run={r} bridge={bridge} progress={progress.get(r.id) ?? null} onOpenDetail={() => setDetailRunId(r.id)} />
                      </ErrorBoundary>
                    </FadeUp>
                  ))}
                </div>
              </>}
            </>
          )}
        </main>

        {/* Wrap each dialog in its own ErrorBoundary: a malformed run record
            or a render bug inside the detail / group view would otherwise
            white-screen the entire app. resetKey rebinds the boundary when
            the underlying run changes so users can recover by re-opening. */}
        <ErrorBoundary resetKey={detailRunId ?? "none"}>
          <RunDetailDialog
            open={detailRunId !== null}
            onOpenChange={(v) => !v && setDetailRunId(null)}
            run={detailRun}
            otherRuns={runs.filter(
              (r) => r.id !== detailRunId && r.status.state === "completed"
            )}
            tags={detailRunId ? getTags(detailRunId) : new Map()}
            onOpenReview={(idx) => detailRunId && openReview(detailRunId, idx)}
            onApplyDone={async (result) => {
              if (!detailRunId) return;
              // After a successful apply, only the photo ids that were
              // actually deleted lose their decisions and tags — files the
              // apply skipped (failed safety check, missing on disk, etc.)
              // keep theirs so the user can adjust and retry.
              const deletedIds = result.deleted_ids;
              if (deletedIds.length > 0) {
                decisionStore.forget(detailRunId, deletedIds);
                // Tags on deleted photos are equally stale — same selective
                // cleanup, keeping tags on failed/skipped files.
                setTags((prev) => {
                  const cur = prev.get(detailRunId);
                  if (!cur || cur.size === 0) return prev;
                  let touched = false;
                  const nextMap = new Map(cur);
                  for (const id of deletedIds) {
                    if (nextMap.delete(id)) touched = true;
                  }
                  if (!touched) return prev;
                  const next = new Map(prev);
                  next.set(detailRunId, nextMap);
                  return next;
                });
                removeTags(detailRunId, deletedIds);
              }
              // Re-read the run: the server leaves deleted files out of its
              // groups, so the review and the apply bar show what's left.
              await refreshRun(detailRunId);
            }}
          />
        </ErrorBoundary>

        {review && (
          <ErrorBoundary resetKey={`${review.runId}:${review.group ?? "overview"}`}>
            {reviewRun?.composition_picks?.length ? (
              <ReviewView
                run={reviewRun}
                group={review.group}
                onRoute={(group) => routeReview({ runId: review.runId, group })}
                onExit={exitReview}
                tags={getTags(review.runId)}
                onSetTag={(photoId, tag) => setPhotoTag(review.runId, photoId, tag)}
                vlmSettings={vlmSettings}
                onOpenSettings={() => setSettingsOpen(true)}
                onOpenShortcuts={() => setShortcutsOpen(true)}
              />
            ) : (
              <div className="fixed inset-0 z-40 bg-background grid place-items-center text-sm text-muted-foreground">
                {runs.length === 0 || reviewRun ? (
                  <Loader2 className="h-5 w-5 animate-spin" />
                ) : (
                  <button type="button" className="underline" onClick={exitReview}>
                    {m.detail.groupUnavailable}
                  </button>
                )}
              </div>
            )}
          </ErrorBoundary>
        )}

        <SettingsDialog
          open={settingsOpen}
          onOpenChange={setSettingsOpen}
          initial={vlmSettings}
          onChange={setVlmSettings}
        />

        <ShortcutsDialog open={shortcutsOpen} onOpenChange={setShortcutsOpen} />

        <Toaster richColors closeButton position="bottom-right" />
      </div>
    </I18nContext.Provider>
  );
}

interface ReviewRoute {
  runId: string;
  /// Composition group (array index); null = the group overview.
  group: number | null;
}

function parseReviewHash(): ReviewRoute | null {
  const m = /^#\/review\/([^/]+)(?:\/(\d+))?$/.exec(window.location.hash);
  if (!m) return null;
  return { runId: decodeURIComponent(m[1]), group: m[2] !== undefined ? Number(m[2]) : null };
}

type AppMode = "scan" | "style";
const MODE_STORAGE_KEY = "photo-pick.mode";

function loadMode(): AppMode {
  try {
    return localStorage.getItem(MODE_STORAGE_KEY) === "style" ? "style" : "scan";
  } catch {
    return "scan";
  }
}

/// Segmented switch between the two top-level tools.
function ModeSwitch({ mode, onChange }: { mode: AppMode; onChange: (m: AppMode) => void }) {
  const m = useM();
  const items: { id: AppMode; label: string; Icon: typeof Images }[] = [
    { id: "scan", label: m.mode.scan, Icon: Images },
    { id: "style", label: m.mode.style, Icon: Palette },
  ];
  return (
    <div role="tablist" className="inline-flex rounded-lg border bg-muted/50 p-0.5 text-sm shrink-0">
      {items.map(({ id, label, Icon }) => (
        <button
          key={id}
          type="button"
          role="tab"
          aria-selected={mode === id}
          onClick={() => onChange(id)}
          className={
            "inline-flex items-center gap-1.5 rounded-md px-3 py-1 transition-colors " +
            (mode === id
              ? "bg-background text-foreground shadow-sm"
              : "text-muted-foreground hover:text-foreground")
          }
        >
          <Icon className="h-3.5 w-3.5" />
          {label}
        </button>
      ))}
    </div>
  );
}
