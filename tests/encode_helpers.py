"""Tokenizer helpers used only by the unit tests.

The shipped package decodes straight from token indices to streamed events
(:func:`muscriptor.events.decode_model_tokens`). The encode direction
(``note_event2event`` / ``encode_note_events``) now lives in the package
(:mod:`muscriptor.tokenizer.encode`), used by the interactive re-decode to
force edited notes as a chunk prefix; it is re-exported here so existing tests
keep their import site. The per-chunk note-list *decode* (``event2note_event`` /
``decode_tokens``) is exercised only by tests and still lives here.
"""

from collections import Counter

from muscriptor.tokenizer.encode import (
    encode_index_map,
    encode_note_events,
    note_event2event,
)
from muscriptor.tokenizer.notes import (
    DRUM_PROGRAM,
    Event,
    NoteEvent,
    TieNoteEvent,
    sort_note_events,
    sort_tie_note_events,
)

__all__ = [
    "encode_index_map",
    "encode_note_events",
    "note_event2event",
    "event2note_event",
    "decode_tokens",
]


def event2note_event(
    events: list[Event], start_time: float = 0.0, frame_rate: int = 100
) -> tuple[list[NoteEvent], list[TieNoteEvent], list[tuple[int, ...]], Counter]:
    assert start_time >= 0.0

    tie_index = None
    program_state = None
    tie_note_events = []
    last_activity = set()
    err_cnt: Counter = Counter()

    for i, e in enumerate(events):
        try:
            if e.type == "tie":
                tie_index = i
                break
            if e.type == "shift":
                break
            elif e.type == "program":
                program_state = e.value
            elif e.type == "pitch":
                if program_state is None:
                    raise ValueError("Err/Missing prg in tie")
                tie_note_events.append(
                    TieNoteEvent(program=program_state, pitch=e.value)
                )
                last_activity.add((program_state, e.value))
        except ValueError as ve:
            err_cnt[str(ve)] += 1

    try:
        if tie_index is None:
            raise ValueError("Err/Missing tie")
        else:
            events = events[tie_index + 1 :]
    except ValueError as ve:
        err_cnt[str(ve)] += 1
        return [], [], [], err_cnt

    note_events = []
    velocity_state = None
    start_tick = round(start_time * frame_rate)
    tick_state = start_tick
    for e in events:
        try:
            if e.type == "shift":
                if e.value <= 0:
                    raise ValueError("Err/Negative shift")
                prev_tick_state = tick_state
                tick_state = start_tick + e.value
                if tick_state <= prev_tick_state:
                    raise ValueError("Err/Shift not strictly monotonic")
            elif e.type == "drum":
                note_events.append(
                    NoteEvent(
                        is_drum=True,
                        program=DRUM_PROGRAM,
                        time=tick_state / frame_rate,
                        velocity=1,
                        pitch=e.value,
                    )
                )
            elif e.type == "program":
                program_state = e.value
            elif e.type == "velocity":
                velocity_state = e.value
            elif e.type == "pitch":
                if program_state is None:
                    raise ValueError("Err/Missing prg")
                elif velocity_state is None:
                    raise ValueError("Err/Missing vel")
                if velocity_state > 0:
                    last_activity.add((program_state, e.value))
                elif velocity_state == 0 and (program_state, e.value) in last_activity:
                    last_activity.remove((program_state, e.value))
                else:
                    raise ValueError("Err/Note off without note on")
                note_events.append(
                    NoteEvent(
                        is_drum=False,
                        program=program_state,
                        time=tick_state / frame_rate,
                        velocity=velocity_state,
                        pitch=e.value,
                    )
                )
            elif e.type == "EOS":
                break
            elif e.type in ("PAD", "UNK"):
                continue
            elif e.type == "tie":
                if tick_state == start_tick:
                    raise ValueError("Err/Multi-tie type 1")
                else:
                    raise ValueError("Err/Multi-tie type 2")
            else:
                raise ValueError("Err/Unknown event")
        except ValueError as ve:
            err_cnt[str(ve)] += 1

    sort_note_events(note_events)
    sort_tie_note_events(tie_note_events)
    return note_events, tie_note_events, list(last_activity), err_cnt


def decode_tokens(
    tokens: list[int],
    vocab: list[Event],
    start_time: float = 0.0,
    frame_rate: int = 100,
) -> tuple[list[NoteEvent], list[TieNoteEvent], list[tuple[int, ...]], Counter]:
    """Decode model token indices into note events via :func:`event2note_event`.

    ``vocab`` is the table returned by :func:`build_event_vocab`.
    """
    events = []
    for idx in tokens:
        if idx < 0 or idx >= len(vocab):
            raise ValueError(f"Unknown event index: {idx}")
        events.append(vocab[idx])
    return event2note_event(events, start_time, frame_rate)
