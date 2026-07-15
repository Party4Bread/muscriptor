"""Encode note events into model token indices.

The inverse of :func:`muscriptor.events.decode_model_tokens`: turn a list of
:class:`~muscriptor.tokenizer.notes.NoteEvent` (plus an optional tie prologue of
notes sustained into the chunk) into the exact token-id sequence the model would
have produced for them. The live transcription path only ever *decodes* tokens,
so historically this direction lived in the tests; it moved here when the
interactive re-decode grew the ability to force the user's *edited* notes as a
chunk prefix (so a re-decode continues from what's on the piano roll, not from
the model's original, now-stale tokens).
"""

from muscriptor.tokenizer.notes import (
    DRUM_PROGRAM,
    Event,
    NoteEvent,
    TieNoteEvent,
    build_event_vocab,
    sort_tie_note_events,
)


def note_event2event(
    note_events: list[NoteEvent],
    tie_note_events: list[TieNoteEvent] | None = None,
    start_time: float = 0.0,
    frame_rate: int = 100,
) -> list[Event]:
    """Turn note events into the decode-table :class:`Event` sequence.

    Times are quantized to ``frame_rate`` and encoded as ``shift`` events
    relative to ``start_time`` (the chunk's seek time). A ``tie`` token always
    terminates the (possibly empty) prologue of sustained-in notes.
    """
    if tie_note_events is not None:
        sort_tie_note_events(tie_note_events)
    note_events.sort(
        key=lambda n: (
            round(n.time * frame_rate),
            n.is_drum,
            n.program,
            n.velocity,
            n.pitch,
        )
    )

    events = []
    start_tick = round(start_time * frame_rate)
    tick_state = start_tick
    program_state = None

    if tie_note_events:
        for tne in tie_note_events:
            if tne.program != program_state:
                events.append(Event(type="program", value=tne.program))
                program_state = tne.program
            events.append(Event(type="pitch", value=tne.pitch))

    events.append(Event(type="tie", value=0))

    velocity_state = None
    for ne in note_events:
        if ne.is_drum and ne.velocity == 0:
            continue

        ne_tick = round(ne.time * frame_rate)
        if ne_tick > tick_state:
            shift_ticks = ne_tick - start_tick
            events.append(Event(type="shift", value=shift_ticks))
            tick_state = ne_tick
        elif ne_tick == tick_state:
            pass
        else:
            raise ValueError(
                f"NoteEvent tick {ne_tick} at time {ne.time} is smaller than "
                f"tick_state {tick_state}."
            )

        if ne.is_drum and ne.velocity == 1:
            if velocity_state != 1 or velocity_state is None:
                events.append(Event(type="velocity", value=1))
                velocity_state = 1
            events.append(Event(type="drum", value=ne.pitch))
        else:
            if ne.program != program_state or program_state is None:
                events.append(Event(type="program", value=ne.program))
                program_state = ne.program
            if ne.velocity != velocity_state or velocity_state is None:
                events.append(Event(type="velocity", value=ne.velocity))
                velocity_state = ne.velocity
            events.append(Event(type="pitch", value=ne.pitch))

    return events


def encode_index_map(max_shift_steps: int) -> dict[tuple[str, int], int]:
    """Inverse of :func:`muscriptor.tokenizer.notes.build_event_vocab`."""
    return {
        (e.type, e.value): i for i, e in enumerate(build_event_vocab(max_shift_steps))
    }


def encode_note_events(
    note_events: list[NoteEvent],
    max_shift_steps: int,
    tie_note_events: list[TieNoteEvent] | None = None,
    start_time: float = 0.0,
    frame_rate: int = 100,
) -> list[int]:
    """Encode note events into model token indices (inverse of decode)."""
    events = note_event2event(note_events, tie_note_events, start_time, frame_rate)
    index = encode_index_map(max_shift_steps)
    return [index[(e.type, e.value)] for e in events]


__all__ = [
    "DRUM_PROGRAM",
    "encode_index_map",
    "encode_note_events",
    "note_event2event",
]
