import { useEffect, useMemo, useRef, useState, type RefObject } from "react";
import clsx from "clsx";
import type { AudioEngine } from "../audio";
import type { PianoRoll, RollNote } from "../pianoroll";
import {
  fetchChunkTokens,
  redecodeChunk,
  TranscribeError,
  type NoteEventMsg,
  type RenderedToken,
} from "../sse";
import type { TranscriptionJob } from "../hooks/useTranscription";
import { label } from "../instruments";

/** Reassemble RollNotes from a re-decode's start/end event pairs. */
function eventsToNotes(events: NoteEventMsg[]): RollNote[] {
  const open = new Map<number, RollNote>();
  const out: RollNote[] = [];
  for (const ev of events) {
    if (ev.type === "start") {
      const note: RollNote = {
        pitch: ev.pitch,
        start: ev.start_time,
        end: ev.start_time,
        instrument: ev.instrument,
        // Stamp a spawn time so the spliced-in notes reveal, cueing the change.
        spawn: performance.now(),
        stackOffset: 0,
      };
      open.set(ev.index, note);
      out.push(note);
    } else {
      const note = open.get(ev.start_event_index);
      if (note) note.end = ev.end_time;
    }
  }
  return out;
}

function fmt(seconds: number): string {
  return `${seconds.toFixed(2)}s`;
}

/**
 * Interactive re-decoding: pick a 5-second chunk, inspect its raw decoded
 * tokens, choose a cut token, and re-run generation from that forced prefix
 * under a chosen instrument. The regenerated notes replace that chunk's window
 * in the piano roll (which re-syncs audio + the MIDI export via the roll's
 * onChange hook).
 */
export function RedecodePanel(props: {
  job: TranscriptionJob;
  rollRef: RefObject<PianoRoll | null>;
  audio: AudioEngine;
}) {
  const { job, rollRef, audio } = props;
  const [chunk, setChunk] = useState(0);
  const [tokens, setTokens] = useState<RenderedToken[] | null>(null);
  const [chunkRange, setChunkRange] = useState<{ seek: number; next: number | null }>({
    seek: 0,
    next: null,
  });
  // Number of prefix tokens to keep; the rest is regenerated. Clicking token i
  // sets cut = i ("regenerate starting here").
  const [cut, setCut] = useState(0);
  const [instruments, setInstruments] = useState<string[]>([]);
  const [available, setAvailable] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const fetchAbort = useRef<AbortController | null>(null);

  // Clamp the selected chunk if the job changes to one with fewer chunks.
  useEffect(() => {
    setChunk((c) => Math.min(c, Math.max(0, job.chunks - 1)));
  }, [job.chunks]);

  // The instrument options (same list the conditioning picker uses).
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const resp = await fetch("/instruments");
        if (!resp.ok) return;
        const data = (await resp.json()) as { instruments: string[] };
        if (!cancelled) setAvailable(data.instruments);
      } catch {
        /* server may not expose it — leave the add-dropdown empty */
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  // Load the chosen chunk's token stream whenever the job or chunk changes.
  useEffect(() => {
    fetchAbort.current?.abort();
    const controller = new AbortController();
    fetchAbort.current = controller;
    setLoading(true);
    setError(null);
    setNotice(null);
    fetchChunkTokens(job.id, chunk, controller.signal)
      .then((res) => {
        if (controller.signal.aborted) return;
        setTokens(res.tokens);
        setChunkRange({ seek: res.seek, next: res.next_seek });
        setCut(0); // default: regenerate the whole chunk
      })
      .catch((e) => {
        if (controller.signal.aborted) return;
        setTokens(null);
        setError(e instanceof TranscribeError && e.userMessage ? e.userMessage : "Couldn't load tokens.");
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [job.id, chunk]);

  const addable = useMemo(
    () => available.filter((n) => !instruments.includes(n)),
    [available, instruments],
  );

  function jumpToPlayhead() {
    if (job.segment > 0) {
      setChunk(Math.min(job.chunks - 1, Math.floor(audio.seconds / job.segment)));
    }
  }

  // The time (s) the prefix is cut at: everything the user has on the roll with
  // an onset before this is kept and forced as context; the rest is regenerated.
  // Cutting at token `cut` uses that token's time; cut 0 keeps nothing (whole
  // chunk), a cut past the last token keeps the whole chunk's notes.
  function cutTime(): number {
    if (tokens === null || tokens.length === 0 || cut <= 0) return chunkRange.seek;
    if (cut >= tokens.length) return chunkRange.next ?? chunkRange.seek + job.segment;
    return tokens[cut].time;
  }

  async function run() {
    const roll = rollRef.current;
    if (!roll || tokens === null) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const ct = cutTime();
      // Send the roll's current (edited) notes that fall in the kept window, so
      // the re-decode continues from what's on screen rather than the model's
      // original tokens. Notes sustained into the chunk (start < seek) are
      // included so their tie is threaded correctly.
      const prefixNotes = roll
        .getNotes()
        .filter((n) => n.end > chunkRange.seek && n.start < ct)
        .map((n) => ({
          pitch: n.pitch,
          start: n.start,
          end: n.end,
          instrument: n.instrument,
        }));
      const res = await redecodeChunk(job.id, chunk, {
        cut,
        instruments,
        prefix_notes: prefixNotes,
        cut_time: ct,
      });
      roll.replaceNotesInWindow(res.seek, res.next_seek, eventsToNotes(res.notes));
      setTokens(res.tokens);
      setChunkRange({ seek: res.seek, next: res.next_seek });
      // Keep the cut where it was so repeated re-rolls from the same point are easy.
      setCut((c) => Math.min(c, res.tokens.length));
      // A note sustaining across a boundary pulls following chunks in too.
      const n = res.redecoded_chunks.length;
      setNotice(
        n > 1
          ? `A sustained note carried the change forward — re-decoded ${n} chunks (${res.redecoded_chunks[0] + 1}–${res.redecoded_chunks[n - 1] + 1}).`
          : null,
      );
    } catch (e) {
      setError(
        e instanceof TranscribeError && e.userMessage
          ? e.userMessage
          : "Re-decode failed. The server may be busy — try again.",
      );
    } finally {
      setBusy(false);
    }
  }

  const rangeText = `${fmt(chunkRange.seek)} – ${chunkRange.next === null ? "end" : fmt(chunkRange.next)}`;

  return (
    <section className="col-span-full flex flex-col gap-3 rounded-card border border-line bg-surface px-4 py-3.5">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
        <strong className="text-content">Re-decode</strong>
        <span className="text-xs text-muted">
          Regenerate a chunk from a chosen point — your edited notes before it
          are kept as context — as a chosen instrument.
        </span>

        <div className="ml-auto flex items-center gap-1.5">
          <button
            className="px-2.5 py-1 text-xs"
            disabled={chunk <= 0}
            onClick={() => setChunk((c) => Math.max(0, c - 1))}
            aria-label="Previous chunk"
          >
            ‹
          </button>
          <span className="min-w-24 text-center font-mono text-xs tabular-nums text-muted">
            chunk {chunk + 1}/{job.chunks}
            <span className="ml-1.5 text-faint">{rangeText}</span>
          </span>
          <button
            className="px-2.5 py-1 text-xs"
            disabled={chunk >= job.chunks - 1}
            onClick={() => setChunk((c) => Math.min(job.chunks - 1, c + 1))}
            aria-label="Next chunk"
          >
            ›
          </button>
          <button className="px-2.5 py-1 text-xs" onClick={jumpToPlayhead} title="Select the chunk under the playhead">
            At playhead
          </button>
        </div>
      </div>

      {/* Target instrument(s) for the regenerated tail. */}
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs text-muted">Regenerate as:</span>
        {instruments.length === 0 && (
          <span className="text-xs italic text-faint">model's choice (unconditioned)</span>
        )}
        {instruments.map((name) => (
          <span
            key={name}
            className="inline-flex select-none items-center gap-1.5 rounded-md border border-accent-glow bg-accent-soft py-0.5 pl-2.5 pr-1.5 text-xs text-content"
          >
            {label(name)}
            <button
              type="button"
              className="grid size-4 place-content-center rounded border-none bg-transparent p-0 text-sm leading-none text-muted hover:border-none hover:bg-white/10 hover:text-content"
              aria-label={`Remove ${label(name)}`}
              onClick={() => setInstruments((xs) => xs.filter((x) => x !== name))}
            >
              ×
            </button>
          </span>
        ))}
        {addable.length > 0 && (
          <select
            className="rounded-md border border-line-strong bg-bg px-2 py-1 text-xs text-content"
            value=""
            onChange={(e) => {
              const v = e.target.value;
              if (v) setInstruments((xs) => [...xs, v]);
              e.currentTarget.blur();
            }}
          >
            <option value="">+ add instrument…</option>
            {addable.map((n) => (
              <option key={n} value={n}>
                {label(n)}
              </option>
            ))}
          </select>
        )}
      </div>

      {/* Token stream: click a token to set the cut. Kept tokens are the forced
          prefix; from the cut on is regenerated. */}
      <div className="max-h-52 overflow-y-auto rounded-md border border-line bg-bg p-1 font-mono text-[11px] leading-tight">
        {loading ? (
          <p className="px-2 py-3 text-muted">Loading tokens…</p>
        ) : tokens === null ? (
          <p className="px-2 py-3 text-faint">No tokens.</p>
        ) : tokens.length === 0 ? (
          <p className="px-2 py-3 text-faint">This chunk generated no tokens (silence).</p>
        ) : (
          <ul className="m-0 flex list-none flex-col p-0">
            {tokens.map((t) => {
              const regenerated = t.index >= cut;
              return (
                <li key={t.index}>
                  {t.index === cut && (
                    <div className="my-0.5 flex items-center gap-2 text-[10px] uppercase tracking-wide text-accent">
                      <span className="h-px flex-1 bg-accent/40" />
                      re-decode from here
                      <span className="h-px flex-1 bg-accent/40" />
                    </div>
                  )}
                  <button
                    type="button"
                    className={clsx(
                      "flex w-full items-baseline gap-2 rounded px-2 py-0.5 text-left hover:bg-white/[0.06]",
                      regenerated ? "text-faint" : "text-content",
                    )}
                    title="Re-decode starting at this token"
                    onClick={() => setCut(t.index)}
                  >
                    <span className="w-8 shrink-0 tabular-nums text-faint">{t.index}</span>
                    <span className="w-16 shrink-0 tabular-nums text-muted">{fmt(t.time)}</span>
                    <span className="flex-1">{t.label}</span>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-3">
        <button
          className={clsx("inline-flex items-center gap-2", !busy && tokens && "btn-primary")}
          disabled={busy || loading || tokens === null}
          onClick={run}
        >
          {busy
            ? "Re-decoding…"
            : cut === 0
              ? "Re-decode whole chunk"
              : `Re-decode from token ${cut}`}
        </button>
        {error && <span className="text-xs text-[#ff6b8a]">{error}</span>}
        {notice && <span className="text-xs text-accent">{notice}</span>}
        <span className="text-xs text-faint">
          {cut === 0
            ? "Regenerates the whole chunk."
            : `Keeps your notes up to ${fmt(cutTime())} as context (your edits included).`}
        </span>
      </div>
    </section>
  );
}
