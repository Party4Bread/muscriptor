"""Tests for TranscriptionModel._generate_token_stream.

These check the streaming contract of the token stream without a real model:
a fake `generate()` yields one row (`[batch]`) per timestep and records how
many timesteps have been pulled, so we can assert that a chunk's events come
out *as soon as that chunk finishes* — before the rest of the batch is even
generated.
"""

from types import SimpleNamespace

import pytest
import torch

from muscriptor.events import ChunkBoundary, ProgressEvent
from muscriptor.transcription_model import TranscriptionModel

EOS = 99


def _run(batches, *, batch_size, seek_times, no_eos_is_ok=False, token_sink=None):
    """Drive _generate_token_stream with a fake model.

    ``batches`` is one list of rows per expected ``generate()`` call; each row
    is the per-chunk token for one timestep. Returns ``(stream, pulled)`` where
    ``pulled`` grows by one entry every time the fake yields a timestep, so its
    length is how far generation has progressed.
    """
    pulled: list[list[int]] = []
    calls = iter(batches)

    def generate(**kwargs):
        for row in next(calls):
            pulled.append(row)
            yield torch.tensor(row)

    fake = SimpleNamespace(
        _model=SimpleNamespace(generate=generate),
        _tokenizer=SimpleNamespace(eos_id=EOS),
    )
    conditions = [object()] * len(seek_times)
    stream = TranscriptionModel._generate_token_stream(
        fake,
        conditions,
        seek_times,
        batch_size,
        max_gen_len=64,
        use_sampling=False,
        temperature=1.0,
        cfg_coef=2.0,
        no_eos_is_ok=no_eos_is_ok,
        token_sink=token_sink,
    )
    return stream, pulled


# ---------------------------------------------------------------------------
# Emitted as soon as possible
# ---------------------------------------------------------------------------


def test_first_chunk_streams_before_the_batch_finishes():
    # batch of 2 chunks: chunk 0 ends at row 2, chunk 1 only at row 4.
    rows = [[10, 20], [11, 21], [EOS, 22], [12, 23], [13, EOS]]
    stream, pulled = _run([rows], batch_size=2, seek_times=[0.0, 5.0])
    it = iter(stream)

    assert next(it) == ChunkBoundary(0.0, 5.0)
    assert len(pulled) == 0  # the boundary is emitted before any generation
    assert next(it) == 10
    assert len(pulled) == 1  # first token after a single timestep
    assert next(it) == 11
    # Chunk 0 is fully streamed having generated only its own timesteps —
    # chunk 1 (which finishes at row 4) has not been generated to completion.
    assert len(pulled) == 2


def test_single_chunk_streams_token_by_token():
    rows = [[10], [11], [12], [EOS]]
    stream, pulled = _run([rows], batch_size=1, seek_times=[0.0])
    it = iter(stream)

    assert next(it) == ChunkBoundary(0.0, None)
    assert len(pulled) == 0
    for expected, count in [(10, 1), (11, 2), (12, 3)]:
        assert next(it) == expected
        assert len(pulled) == count


# ---------------------------------------------------------------------------
# Ordering and buffering
# ---------------------------------------------------------------------------


def test_full_stream_order_for_a_batch():
    rows = [[10, 20], [11, 21], [EOS, 22], [12, 23], [13, EOS]]
    stream, _ = _run([rows], batch_size=2, seek_times=[0.0, 5.0])
    assert list(stream) == [
        ChunkBoundary(0.0, 5.0),
        10,
        11,
        ChunkBoundary(5.0, None),
        20,
        21,
        22,
        23,
        # End of the (only) batch: both chunks done.
        ProgressEvent(completed=2, total=2),
    ]


def test_later_chunk_finishing_first_is_buffered_until_its_turn():
    # chunk 1 hits EOS (row 1) before chunk 0 (row 3); its tokens must wait.
    rows = [[10, 20], [11, EOS], [12, 88], [EOS, 88]]
    stream, _ = _run([rows], batch_size=2, seek_times=[0.0, 5.0])
    assert list(stream) == [
        ChunkBoundary(0.0, 5.0),
        10,
        11,
        12,
        ChunkBoundary(5.0, None),
        20,
        ProgressEvent(completed=2, total=2),
    ]


def test_chunks_across_multiple_batches_stay_in_order():
    # batch_size=1 → one generate() call per chunk.
    batches = [[[10], [11], [EOS]], [[20], [EOS]]]
    stream, _ = _run(batches, batch_size=1, seek_times=[0.0, 5.0])
    assert list(stream) == [
        ChunkBoundary(0.0, 5.0),
        10,
        11,
        # batch_size=1 => a completion anchor trails each chunk.
        ProgressEvent(completed=1, total=2),
        ChunkBoundary(5.0, None),
        20,
        ProgressEvent(completed=2, total=2),
    ]


# ---------------------------------------------------------------------------
# Missing EOS
# ---------------------------------------------------------------------------


def test_missing_eos_raises_by_default():
    rows = [[10, 20], [11, 21]]  # neither chunk emits EOS
    stream, _ = _run([rows], batch_size=2, seek_times=[0.0, 5.0])
    with pytest.raises(RuntimeError, match="did not emit EOS"):
        list(stream)


def test_missing_eos_warns_and_still_emits_when_allowed():
    rows = [[10, 20], [11, 21]]
    stream, _ = _run([rows], batch_size=2, seek_times=[0.0, 5.0], no_eos_is_ok=True)
    with pytest.warns(RuntimeWarning, match="did not emit EOS"):
        events = list(stream)
    assert events == [
        ChunkBoundary(0.0, 5.0),
        10,
        11,
        ChunkBoundary(5.0, None),
        20,
        21,
        ProgressEvent(completed=2, total=2),
    ]


# ---------------------------------------------------------------------------
# Token capture + rendering (interactive re-decode support)
# ---------------------------------------------------------------------------


def test_token_sink_captures_per_chunk_tokens():
    # Two chunks, batch_size=1: chunk 0 = [10, 11, EOS], chunk 1 = [20, EOS].
    sink: dict[int, list[int]] = {}
    stream, _ = _run(
        [[[10], [11], [EOS]], [[20], [EOS]]],
        batch_size=1,
        seek_times=[0.0, 5.0],
        token_sink=sink,
    )
    list(stream)  # drain
    # EOS excluded; every other generated token retained under its chunk index.
    assert sink == {0: [10, 11], 1: [20]}


def _real_model():
    """A TranscriptionModel wired with a real tokenizer but a stub LM.

    render_tokens / _token_label only touch the tokenizer and the
    program→instrument map, so no weights are needed.
    """
    from muscriptor.tokenizer.mt3 import MT3Tokenizer
    from muscriptor.transcription_model import TranscriptionModel

    tok = MT3Tokenizer(instrument_vocabulary="MT3_FULL_PLUS", max_shift_steps=1001)
    return TranscriptionModel(model=object(), tokenizer=tok, device=torch.device("cpu"))


def test_render_tokens_labels_and_times():
    tm = _real_model()
    vocab = tm._tokenizer._vocab

    def idx(etype, value):
        return next(
            i for i, e in enumerate(vocab) if e.type == etype and e.value == value
        )

    tokens = [idx("shift", 10), idx("program", 0), idx("velocity", 1), idx("pitch", 60)]
    out = tm.render_tokens(tokens, seek_time=5.0)

    assert [t["type"] for t in out] == ["shift", "program", "velocity", "pitch"]
    # shift +10 frames at 100 Hz advances the clock to 5.0 + 0.10s; later tokens
    # in the same instant carry that same time.
    assert out[0]["label"] == "shift +10"
    assert out[0]["time"] == pytest.approx(5.1)
    assert "acoustic_piano" in out[1]["label"]
    assert out[1]["time"] == pytest.approx(5.1)
    assert out[2]["label"] == "note-on"
    assert out[3]["label"] == "pitch 60 · C4"


def _redecode_model():
    """A TranscriptionModel with a real tokenizer + a scripted `generate`.

    `_build_conditions` only constructs dataclasses (no model forward), so a
    stub LM whose `generate` echoes the forced prompt and then emits a couple of
    scripted tokens is enough to exercise the whole redecode_chunk wiring
    hermetically. `captured` records the args generate was called with.
    """
    from muscriptor.tokenizer.mt3 import MT3Tokenizer
    from muscriptor.transcription_model import TranscriptionModel

    tok = MT3Tokenizer(instrument_vocabulary="MT3_FULL_PLUS", max_shift_steps=1001)
    captured: dict = {}

    def idx(etype, value):
        return next(
            i for i, e in enumerate(tok._vocab) if e.type == etype and e.value == value
        )

    # Scripted suffix appended after the (echoed) prompt: a pitch, then EOS.
    suffix = [idx("pitch", 60), tok.eos_id]

    def generate(prompt=None, conditions=None, **kwargs):
        captured["prompt"] = None if prompt is None else prompt.tolist()
        captured["conditions"] = conditions
        seq = (prompt[0].tolist() if prompt is not None else []) + suffix
        for t in seq:
            yield torch.tensor([t])

    model = TranscriptionModel(
        model=SimpleNamespace(generate=generate),
        tokenizer=tok,
        device=torch.device("cpu"),
    )
    return model, tok, captured, idx


def test_redecode_chunk_forces_prefix_and_conditions():
    model, tok, captured, idx = _redecode_model()
    # A valid chunk prefix: empty tie-prologue, then a note-onset preamble.
    prompt = [idx("tie", 0), idx("shift", 5), idx("program", 0), idx("velocity", 1)]
    wav = torch.zeros(1, 16000 * 5)  # exactly one 5-second chunk

    tokens, events = model.redecode_chunk(
        wav, chunk_index=0, prompt_tokens=prompt, instruments=["acoustic_piano"]
    )

    # The prefix is forced verbatim; the scripted pitch is appended; EOS dropped.
    assert tokens == prompt + [idx("pitch", 60)]
    assert captured["prompt"] == [prompt]
    # The new instrument reaches the conditioning as its group id ("0").
    (cond,) = captured["conditions"]
    assert cond.text["instrument_group"] == "0"
    # The regenerated pitch decodes to an acoustic-piano note.
    from muscriptor.events import NoteEndEvent, NoteStartEvent

    starts = [e for e in events if isinstance(e, NoteStartEvent)]
    assert len(starts) == 1
    assert starts[0].pitch == 60
    assert starts[0].instrument == "acoustic_piano"
    assert any(isinstance(e, NoteEndEvent) for e in events)


def test_redecode_chunk_no_prompt_generates_from_scratch():
    model, tok, captured, idx = _redecode_model()
    wav = torch.zeros(1, 16000 * 5)
    tokens, _ = model.redecode_chunk(wav, chunk_index=0, prompt_tokens=[])
    # No prompt → generate gets prompt=None and only the scripted suffix returns.
    assert captured["prompt"] is None
    assert tokens == [idx("pitch", 60)]
    # Unconditioned: no instrument group set.
    (cond,) = captured["conditions"]
    assert cond.text["instrument_group"] is None


def test_redecode_chunk_out_of_range_raises():
    model, *_ = _redecode_model()
    wav = torch.zeros(1, 16000 * 5)  # one chunk → index 1 is out of range
    with pytest.raises(ValueError, match="out of range"):
        model.redecode_chunk(wav, chunk_index=1, prompt_tokens=[])


# ---------------------------------------------------------------------------
# Encoding edited notes into a forced prefix (notes_to_prefix_tokens)
# ---------------------------------------------------------------------------


def _note(pitch, start, end, instrument):
    return SimpleNamespace(pitch=pitch, start=start, end=end, instrument=instrument)


def _decode(model, tokens, seek, next_seek):
    """Decode a chunk's tokens back into note events for round-trip checks."""
    from muscriptor.events import ChunkBoundary, decode_model_tokens

    return list(
        decode_model_tokens(
            iter([ChunkBoundary(seek, next_seek), *tokens]),
            model._tokenizer._vocab,
            model._instrument_for_program,
            frame_rate=model._tokenizer.frame_rate,
        )
    )


def test_notes_to_prefix_tokens_keeps_notes_before_the_cut():
    from muscriptor.events import NoteEndEvent, NoteStartEvent

    model = _real_model()
    notes = [
        _note(60, 0.5, 1.0, "acoustic_piano"),  # fully before the cut
        _note(64, 1.5, 4.5, "acoustic_piano"),  # onset before cut, sustains past it
        _note(67, 3.0, 4.0, "acoustic_piano"),  # onset after the cut → dropped
    ]
    prefix = model.notes_to_prefix_tokens(
        notes, chunk_index=0, total_chunks=2, cut_time=2.0
    )
    events = _decode(model, prefix, seek=0.0, next_seek=5.0)
    starts = [e for e in events if isinstance(e, NoteStartEvent)]

    # Only the two onsets before 2.0s are kept, both as acoustic piano.
    assert sorted((s.pitch, round(s.start_time, 2)) for s in starts) == [
        (60, 0.5),
        (64, 1.5),
    ]
    assert all(s.instrument == "acoustic_piano" for s in starts)
    # The note fully inside the window has its real offset (a note-off at 1.0s).
    ends = {
        e.start_event.pitch: round(e.end_time, 2)
        for e in events
        if isinstance(e, NoteEndEvent)
    }
    assert ends[60] == 1.0
    # The note that sustains past the cut is left open in the prefix: exactly one
    # explicit note-off token (for pitch 60), none for pitch 64. The regenerated
    # tail — not this prefix — decides when 64 finally releases.
    vocab = model._tokenizer._vocab
    offs = 0
    prev_vel0 = False
    for t in prefix:
        ev = vocab[t]
        if ev.type == "velocity":
            prev_vel0 = ev.value == 0
        elif ev.type == "pitch":
            if prev_vel0:
                offs += 1
                assert ev.value == 60
    assert offs == 1


def test_notes_to_prefix_tokens_empty_when_cut_at_or_before_seek():
    model = _real_model()
    notes = [_note(60, 5.2, 5.8, "acoustic_piano")]
    # Chunk 1 spans [5, 10); a cut at its seek keeps nothing.
    assert (
        model.notes_to_prefix_tokens(notes, chunk_index=1, total_chunks=2, cut_time=5.0)
        == []
    )
    assert (
        model.notes_to_prefix_tokens(
            notes, chunk_index=1, total_chunks=2, cut_time=None
        )
        == []
    )


def test_notes_to_prefix_tokens_encodes_drums_and_ties():
    from muscriptor.events import NoteStartEvent

    model = _real_model()
    notes = [
        _note(38, 5.4, 5.41, "drums"),  # a drum hit inside chunk 1
        _note(60, 4.0, 6.0, "acoustic_piano"),  # sustained in from chunk 0 → tie
    ]
    prefix = model.notes_to_prefix_tokens(
        notes, chunk_index=1, total_chunks=2, cut_time=6.0
    )
    # The tie prologue names the sustained (program, pitch); a `tie` token ends it.
    vocab = model._tokenizer._vocab
    types = [vocab[t].type for t in prefix]
    assert "tie" in types
    piano_program = model._program_for_instrument("acoustic_piano")
    tie_idx = types.index("tie")
    prologue = [(vocab[t].type, vocab[t].value) for t in prefix[:tie_idx]]
    assert ("program", piano_program) in prologue
    assert ("pitch", 60) in prologue
    # The drum hit decodes back inside the chunk.
    events = _decode(model, prefix, seek=5.0, next_seek=10.0)
    drums = [
        e for e in events if isinstance(e, NoteStartEvent) and e.instrument == "drums"
    ]
    assert [d.pitch for d in drums] == [38]


def test_notes_to_prefix_tokens_unknown_instrument_raises():
    model = _real_model()
    notes = [_note(60, 0.1, 0.2, "definitely_not_an_instrument")]
    with pytest.raises(ValueError):
        model.notes_to_prefix_tokens(notes, chunk_index=0, total_chunks=1, cut_time=4.0)


# ---------------------------------------------------------------------------
# Cascading re-decode (cross-chunk tie coupling)
# ---------------------------------------------------------------------------


def _vocab_idx(tok):
    return lambda etype, value: next(
        i for i, e in enumerate(tok._vocab) if e.type == etype and e.value == value
    )


def test_sustained_set_tracks_open_notes_at_chunk_end():
    model, tok, _, idx = _redecode_model()
    # Opened and left open → sustained across the boundary.
    assert model.sustained_set(
        [
            idx("tie", 0),
            idx("shift", 5),
            idx("program", 0),
            idx("velocity", 1),
            idx("pitch", 60),
        ]
    ) == {(0, 60)}
    # Opened then closed within the chunk → not sustained.
    assert (
        model.sustained_set(
            [
                idx("tie", 0),
                idx("program", 0),
                idx("velocity", 1),
                idx("pitch", 60),
                idx("velocity", 0),
                idx("pitch", 60),
            ]
        )
        == set()
    )
    assert model.sustained_set([]) == set()


def _scripted_redecode_model(scripts):
    """A model whose `generate` yields a scripted token list per call (in order),
    each terminated by EOS. Returns (model, idx-helper)."""
    from muscriptor.tokenizer.mt3 import MT3Tokenizer
    from muscriptor.transcription_model import TranscriptionModel

    tok = MT3Tokenizer(instrument_vocabulary="MT3_FULL_PLUS", max_shift_steps=1001)
    calls = iter(scripts)

    def generate(prompt=None, conditions=None, **kwargs):
        seq = (
            (prompt[0].tolist() if prompt is not None else [])
            + next(calls)
            + [tok.eos_id]
        )
        for t in seq:
            yield torch.tensor([t])

    model = TranscriptionModel(
        model=SimpleNamespace(generate=generate),
        tokenizer=tok,
        device=torch.device("cpu"),
    )
    return model, _vocab_idx(tok)


def test_redecode_no_cross_chunk_effect_stays_in_one_chunk():
    # chunk 0 opens then closes its note → nothing sustains → no cascade.
    idx = _vocab_idx(
        __import__("muscriptor.tokenizer.mt3", fromlist=["MT3Tokenizer"]).MT3Tokenizer(
            "MT3_FULL_PLUS", max_shift_steps=1001
        )
    )
    chunk0 = [
        idx("tie", 0),
        idx("program", 0),
        idx("velocity", 1),
        idx("pitch", 60),
        idx("velocity", 0),
        idx("pitch", 60),
    ]
    model, _ = _scripted_redecode_model([chunk0])
    wav = torch.zeros(1, 16000 * 5 * 3)  # 3 chunks
    new_tokens, events, last_chunk = model.redecode(
        wav,
        start_chunk=0,
        prompt_tokens=[],
        instruments=None,
        prior_tokens={0: [], 1: [], 2: []},
    )
    assert last_chunk == 0
    assert set(new_tokens.keys()) == {0}


def test_redecode_cascades_while_a_note_sustains_across_the_boundary():
    from muscriptor.events import NoteEndEvent, NoteStartEvent

    tok = __import__(
        "muscriptor.tokenizer.mt3", fromlist=["MT3Tokenizer"]
    ).MT3Tokenizer("MT3_FULL_PLUS", max_shift_steps=1001)
    idx = _vocab_idx(tok)
    # chunk 0: opens (0,60) and leaves it ringing → affects chunk 1.
    chunk0 = [
        idx("tie", 0),
        idx("shift", 5),
        idx("program", 0),
        idx("velocity", 1),
        idx("pitch", 60),
    ]
    # chunk 1: opens then closes (0,62) → ends clean → cascade stops here.
    chunk1 = [
        idx("tie", 0),
        idx("shift", 5),
        idx("program", 0),
        idx("velocity", 1),
        idx("pitch", 62),
        idx("velocity", 0),
        idx("pitch", 62),
    ]
    model, _ = _scripted_redecode_model([chunk0, chunk1])
    wav = torch.zeros(1, 16000 * 5 * 3)  # 3 chunks

    new_tokens, events, last_chunk = model.redecode(
        wav,
        start_chunk=0,
        prompt_tokens=[],
        instruments=["voice"],
        prior_tokens={0: [], 1: [], 2: []},
    )
    # The sustain in chunk 0 pulled the re-decode into chunk 1; chunk 1 ends
    # clean so it stops there (chunk 2 is untouched).
    assert last_chunk == 1
    assert set(new_tokens.keys()) == {0, 1}

    starts = {e.pitch: e for e in events if isinstance(e, NoteStartEvent)}
    assert set(starts) == {60, 62}
    # The crossing note (pitch 60) is closed at the chunk boundary (~5.0s) by
    # chunk 1's tie prologue — NOT truncated to a min-duration blip.
    end60 = next(
        e for e in events if isinstance(e, NoteEndEvent) and e.start_event.pitch == 60
    )
    assert end60.end_time > 4.9
