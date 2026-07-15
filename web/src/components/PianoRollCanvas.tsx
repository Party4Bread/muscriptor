import { useEffect, useRef, type Dispatch, type RefObject, type SetStateAction } from "react";
import type { AudioEngine } from "../audio";
import { PianoRoll, KEY_WIDTH, MIN_NOTE_DURATION_SEC, type RollNote } from "../pianoroll";

/** Pixels the cursor must travel before a press counts as a drag (vs. a click). */
const DRAG_THRESHOLD_PX = 3;

/** Default length (seconds) of a note created by a double-click. */
const NEW_NOTE_SEC = 0.25;

export function PianoRollCanvas(props: {
  rollRef: RefObject<PianoRoll | null>;
  audio: AudioEngine;
  setUserScrolled: Dispatch<SetStateAction<boolean>>;
  /** Whether the roll is in correction-edit mode; read live inside handlers. */
  editingRef: RefObject<boolean>;
  /** Instrument new notes are drawn with; read live inside handlers. */
  activeInstrumentRef: RefObject<string | null>;
  /** Called when a note is selected so the app can adopt its instrument. */
  onAdoptInstrument: (name: string) => void;
  /** Fired with the selection size whenever the roll's selection changes. */
  onSelectionChange: (size: number) => void;
  /** Fired after any committed edit so the app can re-sync audio + MIDI export. */
  onEdit: () => void;
}) {
  const {
    rollRef,
    audio,
    setUserScrolled,
    editingRef,
    activeInstrumentRef,
    onAdoptInstrument,
    onSelectionChange,
    onEdit,
  } = props;
  const canvasRef = useRef<HTMLCanvasElement>(null);
  // Read the latest callbacks inside the (stable) effect without re-subscribing.
  const onAdoptRef = useRef(onAdoptInstrument);
  onAdoptRef.current = onAdoptInstrument;
  const onSelectionChangeRef = useRef(onSelectionChange);
  onSelectionChangeRef.current = onSelectionChange;
  const onEditRef = useRef(onEdit);
  onEditRef.current = onEdit;

  useEffect(() => {
    const canvas = canvasRef.current!;
    const roll = new PianoRoll(canvas);
    rollRef.current = roll;
    roll.onChange = () => onEditRef.current();
    roll.onSelectionChange = (size) => onSelectionChangeRef.current(size);

    // Wheel bindings follow the DAW convention (Ableton / FL / Reaper):
    //   ctrl/cmd + scroll → zoom the time axis (also what a macOS trackpad
    //                       pinch fires, so pinch zooms the timeline);
    //   alt/option + scroll → zoom the pitch axis;
    //   shift + scroll → pan the time axis;
    //   plain scroll → vertical wheel pans the pitch axis, horizontal wheel
    //                  (trackpad) pans time.
    // (Pitch zoom via the key strip is the click-drag gesture below.)
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const factor = Math.exp(-e.deltaY * 0.01);
      if (e.altKey) {
        roll.zoomPitch(factor, e.clientY - rect.top);
        setUserScrolled(true);
        return;
      }
      if (e.ctrlKey || e.metaKey) {
        roll.zoomTime(factor, e.clientX - rect.left);
        setUserScrolled(true);
        return;
      }
      if (e.shiftKey) {
        const d = e.deltaX !== 0 ? e.deltaX : e.deltaY;
        if (d !== 0) roll.scrollBy(d / roll.pxPerSec);
      } else {
        if (e.deltaX !== 0) roll.scrollBy(e.deltaX / roll.pxPerSec);
        if (e.deltaY !== 0) roll.scrollPitchBy(-e.deltaY);
      }
      setUserScrolled(true);
    };

    // Correction editing: a press inside the note area, in edit mode, selects /
    // moves / resizes a note, or draws a new one on empty space. State for the
    // in-progress gesture. `mode` is set on the first move (or immediately for a
    // resize / move of an existing note); a press that never moves far enough is
    // a plain click (select, or deselect on empty space).
    type EditGesture = {
      mode: "move" | "resize" | "draw" | "select";
      downX: number;
      downY: number;
      moved: boolean;
      // move: original geometry of every dragged note, to offset from / restore.
      originals?: Map<RollNote, { start: number; end: number; pitch: number }>;
      // resize: the note being stretched + its original end (to restore on a no-op).
      target?: RollNote;
      targetEnd?: number;
      // draw: the instrument to paint with; the note is inserted lazily on drag.
      instrument?: string;
      // select: notes selected before the box drag began (the box adds to these).
      base?: RollNote[];
    };
    let edit: EditGesture | null = null;

    const startEdit = (e: MouseEvent, x: number, y: number) => {
      const hit = roll.hitNote(x, y);
      if (hit) {
        // Shift-click toggles the note in/out of a multi-selection (no drag).
        if (e.shiftKey) {
          roll.select(hit.note, true);
          if (roll.isSelected(hit.note)) onAdoptRef.current(hit.note.instrument);
          edit = null;
          return;
        }
        roll.select(hit.note, false);
        onAdoptRef.current(hit.note.instrument);
        roll.beginEdit();
        if (hit.edge) {
          edit = { mode: "resize", downX: x, downY: y, moved: false, target: hit.note, targetEnd: hit.note.end };
        } else {
          const originals = new Map<RollNote, { start: number; end: number; pitch: number }>();
          for (const n of roll.getSelected()) {
            originals.set(n, { start: n.start, end: n.end, pitch: n.pitch });
          }
          edit = { mode: "move", downX: x, downY: y, moved: false, originals };
        }
        return;
      }
      // Empty space. Shift-drag (or a drag with no instrument to paint) rubber-
      // band-selects notes; otherwise a drag draws a fresh note with the active
      // instrument. A plain click just clears the selection.
      const inst = activeInstrumentRef.current;
      if (e.shiftKey || !inst) {
        // Shift keeps the current selection and adds the boxed notes to it; a
        // plain box (nothing to draw) replaces the selection.
        const base = e.shiftKey ? roll.getSelected() : [];
        if (!e.shiftKey) roll.select(null);
        edit = { mode: "select", downX: x, downY: y, moved: false, base };
        roll.setSelectionRect({ x0: x, y0: y, x1: x, y1: y });
        return;
      }
      roll.select(null);
      edit = { mode: "draw", downX: x, downY: y, moved: false, instrument: inst };
    };

    const moveEdit = (x: number, y: number) => {
      if (!edit) return;
      const far =
        Math.abs(x - edit.downX) > DRAG_THRESHOLD_PX ||
        Math.abs(y - edit.downY) > DRAG_THRESHOLD_PX;
      const dSec = roll.xToSeconds(x) - roll.xToSeconds(edit.downX);
      if (edit.mode === "move" && edit.originals) {
        const dPitch = roll.yToPitch(y) - roll.yToPitch(edit.downY);
        if (far) edit.moved = true;
        for (const [n, o] of edit.originals) {
          const start = Math.max(0, o.start + dSec);
          n.start = start;
          n.end = start + (o.end - o.start);
          n.pitch = roll.clampPitch(o.pitch + dPitch);
          n.stackOffset = 0;
        }
      } else if (edit.mode === "resize" && edit.target) {
        const n = edit.target;
        n.end = Math.max(n.start + MIN_NOTE_DURATION_SEC, roll.xToSeconds(x));
        if (far) edit.moved = true;
      } else if (edit.mode === "select") {
        if (far) edit.moved = true;
        roll.setSelectionRect({ x0: edit.downX, y0: edit.downY, x1: x, y1: y });
        const box = roll.notesInBox(edit.downX, edit.downY, x, y);
        roll.setSelection([...(edit.base ?? []), ...box]);
      } else if (edit.mode === "draw" && edit.instrument) {
        if (!far && !edit.target) return; // wait for a real drag before inserting
        if (!edit.target) {
          // First real movement: capture history, then insert the new note.
          roll.beginEdit();
          const start = Math.max(0, roll.xToSeconds(edit.downX));
          const note: RollNote = {
            pitch: roll.clampPitch(roll.yToPitch(edit.downY)),
            start,
            end: start + MIN_NOTE_DURATION_SEC,
            instrument: edit.instrument,
            stackOffset: 0,
          };
          roll.insertNote(note);
          roll.select(note, false);
          edit.target = note;
        }
        const n = edit.target;
        n.end = Math.max(n.start + MIN_NOTE_DURATION_SEC, roll.xToSeconds(x));
        edit.moved = true;
      }
    };

    const endEdit = () => {
      if (!edit) return;
      if (edit.mode === "select") {
        // Selection isn't an edit — no history, just drop the rubber-band box.
        roll.setSelectionRect(null);
        edit = null;
        return;
      }
      if (edit.mode === "move" && !edit.moved && edit.originals) {
        // A click that didn't drag: undo the sub-threshold nudge so nothing changes.
        for (const [n, o] of edit.originals) {
          n.start = o.start;
          n.end = o.end;
          n.pitch = o.pitch;
        }
        roll.commitEdit(false);
      } else if (edit.mode === "resize" && !edit.moved && edit.target && edit.targetEnd !== undefined) {
        edit.target.end = edit.targetEnd;
        roll.commitEdit(false);
      } else if (edit.mode === "draw" && !edit.target) {
        // Pressed on empty space but never dragged — just a deselect, no note.
        roll.commitEdit(false);
      } else {
        roll.commitEdit(edit.moved);
      }
      edit = null;
    };

    // Double-click on empty space in edit mode drops a short note with the
    // active instrument — a quick way to add one without dragging.
    const onDblClick = (e: MouseEvent) => {
      if (!editingRef.current) return;
      const rect = canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      if (x < KEY_WIDTH) return;
      if (roll.hitNote(x, y)) return;
      const inst = activeInstrumentRef.current;
      if (!inst) return;
      e.preventDefault();
      roll.beginEdit();
      const start = Math.max(0, roll.xToSeconds(x));
      const note: RollNote = {
        pitch: roll.clampPitch(roll.yToPitch(y)),
        start,
        end: start + NEW_NOTE_SEC,
        instrument: inst,
        stackOffset: 0,
      };
      roll.insertNote(note);
      roll.select(note, false);
      roll.commitEdit(true);
    };

    // Undo / redo work whenever the roll has history — so a re-decode can be
    // undone without first entering edit mode. Delete / Escape act on the
    // selection and stay gated to edit mode. Never fires while a form control
    // is focused (so the export menu etc. keep their native keys).
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "BUTTON" || tag === "SELECT" || tag === "TEXTAREA") return;
      const mod = e.metaKey || e.ctrlKey;
      if (mod && (e.key === "z" || e.key === "Z")) {
        e.preventDefault();
        if (e.shiftKey) roll.redo();
        else roll.undo();
        return;
      }
      if (mod && (e.key === "y" || e.key === "Y")) {
        e.preventDefault();
        roll.redo();
        return;
      }
      if (!editingRef.current) return;
      if ((e.key === "Delete" || e.key === "Backspace") && roll.selectionSize > 0) {
        e.preventDefault();
        roll.deleteSelected();
      } else if (e.key === "Escape") {
        roll.clearSelection();
      }
    };

    // Scrubbing: press-and-drag in the note area moves the playhead live under
    // the cursor (with follow mode on, the view scrolls along). Playback pauses
    // for the duration of the drag and resumes from the release point. The
    // move/up handlers live on the window so the scrub survives the pointer
    // leaving the canvas — dragging out past the left edge clamps to the start.
    // A plain click is just a zero-length scrub, so click-to-seek still works.
    // (In edit mode the note area is captured by the editing gesture instead.)
    let scrub: { wasPlaying: boolean } | null = null;
    const scrubTo = (clientX: number) => {
      const rect = canvas.getBoundingClientRect();
      // Leaving the canvas on the left means "to the start" — a stationary
      // cursor gets no more mousemove events, so it could never out-scroll
      // the view to reach 0 otherwise.
      const t =
        clientX < rect.left ? 0 : Math.max(0, roll.xToSeconds(clientX - rect.left));
      // Clock-only seek per move (a full seek() re-schedules every note); the
      // rAF loop reads it back into the roll's playhead each frame.
      audio.scrubTo(t);
      roll.setPlayhead(t);
    };

    // Ableton-style key-strip gesture: click-drag on the keyboard zooms the
    // pitch axis horizontally (drag right = zoom in) and pans it vertically
    // (grab-style). Anchored on the cursor's pitch.
    let keyDrag: { x: number; y: number } | null = null;
    const onMouseDown = (e: MouseEvent) => {
      const rect = canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      if (editingRef.current && x >= KEY_WIDTH) {
        startEdit(e, x, y);
        e.preventDefault();
        return;
      }
      if (x >= KEY_WIDTH) {
        scrub = { wasPlaying: audio.state === "started" };
        if (scrub.wasPlaying) audio.pause();
        scrubTo(e.clientX);
      } else {
        keyDrag = { x, y };
      }
      e.preventDefault();
    };
    const onMouseMove = (e: MouseEvent) => {
      const rect = canvas.getBoundingClientRect();
      if (edit) {
        moveEdit(e.clientX - rect.left, e.clientY - rect.top);
        return;
      }
      if (scrub) {
        scrubTo(e.clientX);
        return;
      }
      if (keyDrag) {
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        const dx = x - keyDrag.x;
        const dy = y - keyDrag.y;
        if (dx !== 0) roll.zoomPitch(Math.exp(dx * 0.01), y);
        if (dy !== 0) roll.scrollPitchBy(dy);
        keyDrag = { x, y };
        setUserScrolled(true);
        return;
      }
      // Cursor feedback. In edit mode: resize handle near a note's right edge,
      // move over a note body, crosshair over empty space (draw). Otherwise the
      // key-strip resize hint.
      const x = e.clientX - rect.left;
      if (editingRef.current && x >= KEY_WIDTH) {
        const hit = roll.hitNote(x, e.clientY - rect.top);
        canvas.style.cursor = hit
          ? hit.edge
            ? "ew-resize"
            : "move"
          : activeInstrumentRef.current
            ? "crosshair"
            : "default";
        return;
      }
      canvas.style.cursor = x < KEY_WIDTH ? "ew-resize" : "default";
    };
    const onMouseUp = () => {
      if (edit) {
        endEdit();
        return;
      }
      if (scrub) {
        // One real seek to rebuild the (one-shot) note schedule from the
        // release point, then resume if the drag interrupted playback.
        audio.seek(audio.seconds);
        if (scrub.wasPlaying) audio.play();
        scrub = null;
      }
      keyDrag = null;
    };

    // Touch: one finger drags the view (left/right scrolls time, up/down pans
    // the pitch axis when zoomed); two fingers pinch to zoom — horizontal
    // spread zooms time, vertical spread zooms the pitch axis.
    let pan: { x: number; y: number } | null = null;
    let pinch: { dx: number; dy: number } | null = null;
    const pinchSpan = (t: TouchList) => ({
      dx: Math.abs(t[0].clientX - t[1].clientX),
      dy: Math.abs(t[0].clientY - t[1].clientY),
    });

    const onTouchStart = (e: TouchEvent) => {
      if (e.touches.length === 2) {
        pinch = pinchSpan(e.touches);
        pan = null;
        e.preventDefault();
      } else if (e.touches.length === 1) {
        pan = { x: e.touches[0].clientX, y: e.touches[0].clientY };
      }
    };

    const onTouchMove = (e: TouchEvent) => {
      const rect = canvas.getBoundingClientRect();
      if (pinch && e.touches.length === 2) {
        e.preventDefault();
        const span = pinchSpan(e.touches);
        const cx = (e.touches[0].clientX + e.touches[1].clientX) / 2 - rect.left;
        const cy = (e.touches[0].clientY + e.touches[1].clientY) / 2 - rect.top;
        const MIN = 12; // ignore tiny spans where the ratio gets noisy
        if (pinch.dx > MIN && span.dx > MIN) roll.zoomTime(span.dx / pinch.dx, cx);
        if (pinch.dy > MIN && span.dy > MIN) roll.zoomPitch(span.dy / pinch.dy, cy);
        pinch = span;
        setUserScrolled(true);
      } else if (pan && e.touches.length === 1) {
        e.preventDefault();
        const t = e.touches[0];
        roll.scrollBy(-(t.clientX - pan.x) / roll.pxPerSec);
        roll.scrollPitchBy(t.clientY - pan.y);
        pan = { x: t.clientX, y: t.clientY };
        setUserScrolled(true);
      }
    };

    const onTouchEnd = (e: TouchEvent) => {
      if (e.touches.length < 2) pinch = null;
      if (e.touches.length === 0) pan = null;
    };

    canvas.addEventListener("wheel", onWheel, { passive: false });
    canvas.addEventListener("touchstart", onTouchStart, { passive: false });
    canvas.addEventListener("touchmove", onTouchMove, { passive: false });
    canvas.addEventListener("touchend", onTouchEnd, { passive: false });
    canvas.addEventListener("mousedown", onMouseDown);
    canvas.addEventListener("dblclick", onDblClick);
    window.addEventListener("mousemove", onMouseMove);
    window.addEventListener("mouseup", onMouseUp);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      canvas.removeEventListener("wheel", onWheel);
      canvas.removeEventListener("touchstart", onTouchStart);
      canvas.removeEventListener("touchmove", onTouchMove);
      canvas.removeEventListener("touchend", onTouchEnd);
      canvas.removeEventListener("mousedown", onMouseDown);
      canvas.removeEventListener("dblclick", onDblClick);
      window.removeEventListener("mousemove", onMouseMove);
      window.removeEventListener("mouseup", onMouseUp);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [audio, rollRef, setUserScrolled, editingRef, activeInstrumentRef]);

  return (
    <section className="relative col-start-1 overflow-hidden rounded-card border border-line bg-[linear-gradient(180deg,rgba(255,255,255,0.02),transparent_60px),#0a0b0e] p-0 shadow-[0_1px_0_rgba(255,255,255,0.04)_inset,0_18px_40px_-28px_rgba(0,0,0,0.9)] animate-rise [animation-delay:0.12s]">
      <canvas className="block h-[420px] w-full" width={1200} height={400} ref={canvasRef} />
    </section>
  );
}
