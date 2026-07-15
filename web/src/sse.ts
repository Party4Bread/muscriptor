/** A failed `/transcribe` request. `userMessage`, when set, is a server-sent
 *  explanation safe to show the user (e.g. "could not decode audio file …"). */
export class TranscribeError extends Error {
  readonly userMessage?: string;
  readonly status?: number;
  constructor(message: string, opts: { userMessage?: string; status?: number } = {}) {
    super(message);
    this.name = "TranscribeError";
    this.userMessage = opts.userMessage;
    this.status = opts.status;
  }
}

/** One corrected note in an /export-midi request. */
export interface ExportNote {
  pitch: number;
  start: number;
  end: number;
  instrument: string;
}

/**
 * Rebuild the MIDI file from an edited note set. The server runs the same
 * assembly + cleanup the live transcription uses, so a corrected export is
 * byte-consistent with a fresh transcription of the same notes. Returns the
 * `.mid` file as a Blob; throws on a non-OK response.
 */
export async function exportMidi(
  notes: ExportNote[],
  signal?: AbortSignal,
): Promise<Blob> {
  const resp = await fetch("/export-midi", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ notes }),
    signal,
  });
  if (!resp.ok) {
    let detail: string | undefined;
    try {
      const body = await resp.json();
      if (body && typeof body.detail === "string") detail = body.detail;
    } catch {
      // Non-JSON body — leave detail unset.
    }
    throw new TranscribeError(`server returned ${resp.status}`, {
      userMessage: detail,
      status: resp.status,
    });
  }
  return resp.blob();
}

/** One decoded token, annotated by the server for the inspector UI. */
export interface RenderedToken {
  index: number;
  id: number;
  type: string;
  value: number;
  label: string;
  /** Absolute time (s) the decode state machine is at when this token fires. */
  time: number;
}

/** A note event as re-decode returns it (same shape as the /transcribe stream). */
export type NoteEventMsg =
  | { type: "start"; pitch: number; start_time: number; index: number; instrument: string }
  | { type: "end"; end_time: number; start_event_index: number };

/** A chunk's token stream + the time window it covers. */
export interface ChunkTokens {
  index: number;
  seek: number;
  next_seek: number | null;
  tokens: RenderedToken[];
}

/** Result of a re-decode: the new token stream plus the chunk's note events. */
export interface RedecodeResult extends ChunkTokens {
  notes: NoteEventMsg[];
  /** Every chunk that was re-decoded — more than one when the change cascaded
   *  across a boundary that a note sustained over. `next_seek` spans them all. */
  redecoded_chunks: number[];
}

async function jsonOrThrow<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let detail: string | undefined;
    try {
      const body = await resp.json();
      if (body && typeof body.detail === "string") detail = body.detail;
    } catch {
      // Non-JSON body — leave detail unset.
    }
    throw new TranscribeError(`server returned ${resp.status}`, {
      userMessage: detail,
      status: resp.status,
    });
  }
  return resp.json() as Promise<T>;
}

/** Fetch the retained token stream for one chunk of a transcription job. */
export async function fetchChunkTokens(
  jobId: string,
  index: number,
  signal?: AbortSignal,
): Promise<ChunkTokens> {
  return jsonOrThrow(await fetch(`/redecode/${jobId}/chunk/${index}`, { signal }));
}

/**
 * Re-decode a chunk, regenerating the tail under `instruments` (empty =
 * unconditioned). The forced prefix is either the edited notes kept up to
 * `cut_time` (`prefix_notes`, what the UI sends so edits are honored) or, as a
 * fallback, the first `cut` original tokens. Returns the new tokens + notes.
 */
export async function redecodeChunk(
  jobId: string,
  index: number,
  body: {
    cut: number;
    instruments: string[];
    prefix_notes?: ExportNote[];
    cut_time?: number;
  },
  signal?: AbortSignal,
): Promise<RedecodeResult> {
  return jsonOrThrow(
    await fetch(`/redecode/${jobId}/chunk/${index}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    }),
  );
}

/** Stream SSE `data:` JSON payloads from a POST upload of `file`. */
export async function* streamTranscribe(
  url: string,
  file: File,
  extra?: Record<string, string | string[]>,
  signal?: AbortSignal,
): AsyncGenerator<unknown> {
  const form = new FormData();
  form.append("file", file, file.name);
  if (extra) {
    for (const [k, v] of Object.entries(extra)) {
      if (Array.isArray(v)) {
        for (const item of v) form.append(k, item);
      } else {
        form.append(k, v);
      }
    }
  }
  const resp = await fetch(url, { method: "POST", body: form, signal });
  if (!resp.ok || !resp.body) {
    // FastAPI's HTTPException bodies are `{"detail": "..."}`. Pull the detail
    // out (when present) so the UI can show why the upload was rejected
    // instead of a bare status code.
    let detail: string | undefined;
    try {
      const body = await resp.json();
      if (body && typeof body.detail === "string") detail = body.detail;
    } catch {
      // Non-JSON body (or network error reading it) — leave detail unset.
    }
    throw new TranscribeError(`server returned ${resp.status}`, {
      userMessage: detail,
      status: resp.status,
    });
  }
  const reader = resp.body
    .pipeThrough(new TextDecoderStream())
    .getReader();
  let buf = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += value;
    let sep: number;
    while ((sep = buf.indexOf("\n\n")) !== -1) {
      const chunk = buf.slice(0, sep);
      buf = buf.slice(sep + 2);
      for (const line of chunk.split("\n")) {
        if (line.startsWith("data: ")) {
          yield JSON.parse(line.slice(6));
        }
      }
    }
  }
}
