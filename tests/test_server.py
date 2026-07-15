"""Hermetic tests for the FastAPI transcription server.

Uses a fake transcriber so no weights / audio decoding is required.
"""

import base64
import json
import wave
from pathlib import Path
from unittest.mock import create_autospec

from fastapi.testclient import TestClient

from muscriptor.events import NoteEndEvent, NoteStartEvent, ProgressEvent
from muscriptor.server import (
    ExportNote,
    create_app,
    event_to_dict,
    export_notes_to_events,
)
from muscriptor.transcription_model import TranscriptionModel


FAKE_MIDI = b"FAKE_MIDI_BYTES"


def make_model(events=(), midi=FAKE_MIDI, num_chunks=1):
    """A mock standing in for TranscriptionModel.

    Autospec'd against the real class so the mock fakes isinstance and keeps method signatures in sync with what the
    server calls — but no weights or audio decoding are loaded.
    """
    import torch

    model = create_autospec(TranscriptionModel, instance=True)
    model.transcribe.return_value = list(events)
    model.events_to_midi_bytes.return_value = midi
    # The interactive re-decode path caches a decoded waveform + chunk count.
    # Autospec turns class attributes into mocks, so restore the real geometry.
    model.SAMPLE_RATE = 16000
    model.SEGMENT_DURATION = 5.0
    model.load_wav.return_value = torch.zeros(1, num_chunks * 16000 * 5)
    model.num_chunks.return_value = num_chunks
    return model


def _wav_bytes(tmp_path: Path) -> bytes:
    """Write a tiny silent WAV so the upload payload is a real file."""
    p = tmp_path / "silent.wav"
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)
    return p.read_bytes()


def _flac_bytes(sample_rate: int = 22050, n_frames: int = 1600) -> bytes:
    """Encode a tiny silent mono FLAC in memory via soundfile (non-WAV path)."""
    import io

    import numpy as np
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.zeros(n_frames, dtype="float32"), sample_rate, format="FLAC")
    return buf.getvalue()


def _parse_sse(body: str) -> list[dict]:
    """Parse SSE `data: <json>` lines into a list of dicts."""
    out: list[dict] = []
    for chunk in body.split("\n\n"):
        chunk = chunk.strip()
        if not chunk:
            continue
        assert chunk.startswith("data: "), f"unexpected SSE chunk: {chunk!r}"
        out.append(json.loads(chunk[len("data: ") :]))
    return out


def test_event_to_dict_start_and_end():
    start = NoteStartEvent(pitch=60, start_time=0.5, index=0, instrument="piano")
    end = NoteEndEvent(end_time=1.5, start_event=start)
    assert event_to_dict(start) == {
        "type": "start",
        "pitch": 60,
        "start_time": 0.5,
        "index": 0,
        "instrument": "piano",
    }
    assert event_to_dict(end) == {
        "type": "end",
        "end_time": 1.5,
        "start_event_index": 0,
    }


def test_transcribe_streams_sse_events(tmp_path):
    s0 = NoteStartEvent(pitch=60, start_time=0.0, index=0, instrument="piano")
    s1 = NoteStartEvent(pitch=64, start_time=0.1, index=1, instrument="guitar")
    events = [
        s0,
        NoteEndEvent(end_time=0.5, start_event=s0),
        s1,
        NoteEndEvent(end_time=0.6, start_event=s1),
    ]
    model = make_model(events)
    client = TestClient(create_app(model))

    payload = _wav_bytes(tmp_path)
    resp = client.post(
        "/transcribe",
        files={"file": ("silent.wav", payload, "audio/wav")},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    parsed = _parse_sse(resp.text)
    # A leading job event (for interactive re-decode), then the note events,
    # then a trailing base64-encoded MIDI event.
    assert parsed[0]["type"] == "job"
    assert parsed[1:-1] == [event_to_dict(e) for e in events]
    assert parsed[-1] == {
        "type": "midi",
        "data": base64.b64encode(FAKE_MIDI).decode("ascii"),
    }
    assert model.transcribe.call_count == 1


def test_transcribe_forwards_progress(tmp_path):
    s0 = NoteStartEvent(pitch=60, start_time=0.0, index=0, instrument="piano")
    events = [
        ProgressEvent(completed=0, total=2),
        s0,
        NoteEndEvent(end_time=0.5, start_event=s0),
        ProgressEvent(completed=1, total=2),
        ProgressEvent(completed=2, total=2),
    ]
    model = make_model(events)
    client = TestClient(create_app(model))

    resp = client.post(
        "/transcribe",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
    )
    assert resp.status_code == 200
    parsed = _parse_sse(resp.text)

    # Progress events surface as their own SSE type, interleaved with notes.
    assert {"type": "progress", "completed": 0, "total": 2} in parsed
    assert {"type": "progress", "completed": 2, "total": 2} in parsed
    # ...but are kept out of the note list the MIDI file is built from.
    (built,) = model.events_to_midi_bytes.call_args.args
    assert all(not isinstance(e, ProgressEvent) for e in built)


def test_transcribe_empty_stream(tmp_path):
    model = make_model()
    client = TestClient(create_app(model))
    resp = client.post(
        "/transcribe",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
    )
    assert resp.status_code == 200
    # No notes, but the leading job event and trailing MIDI event are emitted.
    parsed = _parse_sse(resp.text)
    assert parsed[0]["type"] == "job"
    assert parsed[1:] == [
        {"type": "midi", "data": base64.b64encode(FAKE_MIDI).decode("ascii")}
    ]


def test_transcribe_missing_file():
    client = TestClient(create_app(make_model()))
    resp = client.post("/transcribe")
    assert resp.status_code == 422


def test_transcribe_passes_tensor_not_path(tmp_path):
    """Server must hand the model an in-memory (tensor, sr) tuple — no disk."""
    import torch

    model = make_model()
    client = TestClient(create_app(model))
    resp = client.post(
        "/transcribe",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
    )
    assert resp.status_code == 200
    audio = model.transcribe.call_args.args[0]
    assert isinstance(audio, tuple)
    tensor, sr = audio
    assert isinstance(tensor, torch.Tensor)
    assert sr == 16000
    assert tensor.shape[-1] == 1600  # samples we wrote


def test_transcribe_rejects_invalid_wav():
    # An undecodable upload is the client's fault: the endpoint reports 400.
    client = TestClient(create_app(make_model()), raise_server_exceptions=False)
    resp = client.post(
        "/transcribe",
        files={"file": ("garbage.wav", b"not a wav at all", "audio/wav")},
    )
    assert resp.status_code == 400


def test_transcribe_accepts_non_wav_audio():
    """A non-WAV upload (FLAC) decodes via soundfile and reaches the model."""
    import torch

    model = make_model()
    client = TestClient(create_app(model))
    resp = client.post(
        "/transcribe",
        files={"file": ("clip.flac", _flac_bytes(sample_rate=22050), "audio/flac")},
    )
    assert resp.status_code == 200
    audio = model.transcribe.call_args.args[0]
    assert isinstance(audio, tuple)
    tensor, sr = audio
    assert isinstance(tensor, torch.Tensor)
    # Decoded by soundfile, not resampled by the server — sample rate preserved.
    assert sr == 22050
    assert tensor.shape[-1] == 1600


def test_transcribe_rejects_undecodable_file():
    """Bytes that are neither WAV nor anything libsndfile reads → 400."""
    client = TestClient(create_app(make_model()), raise_server_exceptions=False)
    resp = client.post(
        "/transcribe",
        files={"file": ("mystery.mp3", b"\x00\x01 not audio \x02\x03", "audio/mpeg")},
    )
    assert resp.status_code == 400


def test_transcribe_passes_instruments(tmp_path):
    model = make_model()
    client = TestClient(create_app(model))
    resp = client.post(
        "/transcribe",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
        data={"instruments": ["violin", "drums"]},
    )
    assert resp.status_code == 200
    assert model.transcribe.call_args.kwargs["instruments"] == ["violin", "drums"]


def test_export_notes_to_events_pairs_start_and_end():
    notes = [
        ExportNote(pitch=60, start=0.0, end=0.5, instrument="acoustic_piano"),
        ExportNote(pitch=64, start=0.25, end=1.0, instrument="drums"),
    ]
    events = export_notes_to_events(notes)
    # Each note becomes a start immediately followed by its matching end, with a
    # fresh, unique index per note.
    assert [type(e).__name__ for e in events] == [
        "NoteStartEvent",
        "NoteEndEvent",
        "NoteStartEvent",
        "NoteEndEvent",
    ]
    s0, e0, s1, e1 = events
    assert (s0.pitch, s0.start_time, s0.index, s0.instrument) == (
        60,
        0.0,
        0,
        "acoustic_piano",
    )
    assert e0.end_time == 0.5 and e0.start_event_index == 0
    assert (s1.pitch, s1.index, s1.instrument) == (64, 1, "drums")
    assert e1.end_time == 1.0 and e1.start_event_index == 1


def test_export_midi_returns_assembled_bytes():
    model = make_model()
    client = TestClient(create_app(model))
    resp = client.post(
        "/export-midi",
        json={
            "notes": [
                {"pitch": 60, "start": 0.0, "end": 0.5, "instrument": "acoustic_piano"},
                {"pitch": 64, "start": 0.5, "end": 1.0, "instrument": "drums"},
            ]
        },
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/midi"
    assert resp.content == FAKE_MIDI
    # The edited notes were assembled through the shared MIDI path.
    (built,) = model.events_to_midi_bytes.call_args.args
    built = list(built)
    assert len(built) == 4  # two notes → start+end each


def test_export_midi_empty_notes():
    model = make_model()
    client = TestClient(create_app(model))
    resp = client.post("/export-midi", json={"notes": []})
    assert resp.status_code == 200
    assert resp.content == FAKE_MIDI


def test_export_midi_rejects_bad_payload():
    client = TestClient(create_app(make_model()), raise_server_exceptions=False)
    # Missing the required `notes` field entirely.
    assert client.post("/export-midi", json={}).status_code == 422
    # A note missing a required field.
    resp = client.post("/export-midi", json={"notes": [{"pitch": 60}]})
    assert resp.status_code == 422


def _mint_job(client, tmp_path, num_chunks=1):
    """Run a transcription and return the job id from its leading job event."""
    resp = client.post(
        "/transcribe",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
    )
    assert resp.status_code == 200
    job = next(p for p in _parse_sse(resp.text) if p["type"] == "job")
    return job["id"]


def test_transcribe_emits_job_event(tmp_path):
    model = make_model(num_chunks=3)
    client = TestClient(create_app(model))
    resp = client.post(
        "/transcribe",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
    )
    job = next(p for p in _parse_sse(resp.text) if p["type"] == "job")
    assert isinstance(job["id"], str) and job["id"]
    assert job["chunks"] == 3
    assert job["segment"] == 5.0


def test_redecode_chunk_tokens_ok(tmp_path):
    model = make_model(num_chunks=2)
    model.render_tokens.return_value = [
        {
            "index": 0,
            "id": 5,
            "type": "shift",
            "value": 10,
            "label": "shift +10",
            "time": 0.1,
        }
    ]
    client = TestClient(create_app(model))
    job_id = _mint_job(client, tmp_path, num_chunks=2)

    resp = client.get(f"/redecode/{job_id}/chunk/0")
    assert resp.status_code == 200
    body = resp.json()
    assert body["index"] == 0
    assert body["seek"] == 0.0
    assert body["next_seek"] == 5.0  # a following chunk exists
    assert body["tokens"] == model.render_tokens.return_value


def test_redecode_chunk_tokens_last_chunk_has_no_next(tmp_path):
    model = make_model(num_chunks=2)
    model.render_tokens.return_value = []
    client = TestClient(create_app(model))
    job_id = _mint_job(client, tmp_path, num_chunks=2)
    body = client.get(f"/redecode/{job_id}/chunk/1").json()
    assert body["seek"] == 5.0
    assert body["next_seek"] is None


def test_redecode_unknown_job_is_404():
    client = TestClient(create_app(make_model()), raise_server_exceptions=False)
    assert client.get("/redecode/nope/chunk/0").status_code == 404
    assert client.post("/redecode/nope/chunk/0", json={"cut": 0}).status_code == 404


def test_redecode_chunk_out_of_range_is_404(tmp_path):
    client = TestClient(
        create_app(make_model(num_chunks=1)), raise_server_exceptions=False
    )
    job_id = _mint_job(client, tmp_path, num_chunks=1)
    assert client.get(f"/redecode/{job_id}/chunk/5").status_code == 404


def test_redecode_run_ok(tmp_path):
    start = NoteStartEvent(
        pitch=60, start_time=0.1, index=0, instrument="clean_electric_guitar"
    )
    end = NoteEndEvent(end_time=0.4, start_event=start)
    model = make_model(num_chunks=2)
    # redecode returns (new_tokens_by_chunk, events, last_chunk).
    model.redecode.return_value = ({0: [1, 2, 3]}, [start, end], 0)
    model.render_tokens.return_value = [{"index": 0, "label": "program 27"}]
    client = TestClient(create_app(model))
    job_id = _mint_job(client, tmp_path, num_chunks=2)

    resp = client.post(
        f"/redecode/{job_id}/chunk/0",
        json={"cut": 0, "instruments": ["clean_electric_guitar"]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["seek"] == 0.0 and body["next_seek"] == 5.0
    assert body["redecoded_chunks"] == [0]  # no cascade
    assert body["notes"] == [event_to_dict(start), event_to_dict(end)]
    assert body["tokens"] == model.render_tokens.return_value
    # The chunk index, forced prefix, and instruments reach the model.
    args = model.redecode.call_args.args
    assert args[1] == 0  # start chunk
    assert args[2] == []  # empty prefix (no tokens captured by the mock)
    assert args[3] == ["clean_electric_guitar"]


def test_redecode_run_uses_edited_notes_as_prefix(tmp_path):
    """With `prefix_notes`, the server encodes the edited notes (up to
    `cut_time`) into the forced prefix instead of slicing original tokens."""
    start = NoteStartEvent(pitch=60, start_time=0.1, index=0, instrument="voice")
    end = NoteEndEvent(end_time=0.4, start_event=start)
    model = make_model(num_chunks=2)
    model.notes_to_prefix_tokens.return_value = [7, 8, 9]
    model.redecode.return_value = ({0: [7, 8, 9]}, [start, end], 0)
    model.render_tokens.return_value = [{"index": 0, "label": "x"}]
    client = TestClient(create_app(model))
    job_id = _mint_job(client, tmp_path, num_chunks=2)

    notes = [{"pitch": 60, "start": 0.2, "end": 0.9, "instrument": "voice"}]
    resp = client.post(
        f"/redecode/{job_id}/chunk/0",
        json={
            "cut": 5,  # ignored when prefix_notes is present
            "instruments": ["voice"],
            "prefix_notes": notes,
            "cut_time": 1.5,
        },
    )
    assert resp.status_code == 200
    # The edited notes + chunk geometry + cut_time reach the encoder.
    enc_args = model.notes_to_prefix_tokens.call_args.args
    assert [n.pitch for n in enc_args[0]] == [60]
    assert enc_args[1] == 0  # chunk index
    assert enc_args[2] == 2  # total chunks
    assert enc_args[3] == 1.5  # cut_time
    # The encoded tokens — not an original-token slice — become the prefix.
    assert model.redecode.call_args.args[2] == [7, 8, 9]


def test_redecode_run_prefix_notes_unknown_instrument_is_400(tmp_path):
    """An edited note naming an instrument with no program → 400, not 500."""
    model = make_model(num_chunks=1)
    model.notes_to_prefix_tokens.side_effect = ValueError("Unknown instrument name")
    client = TestClient(create_app(model), raise_server_exceptions=False)
    job_id = _mint_job(client, tmp_path, num_chunks=1)
    resp = client.post(
        f"/redecode/{job_id}/chunk/0",
        json={
            "instruments": [],
            "prefix_notes": [
                {"pitch": 60, "start": 0.1, "end": 0.2, "instrument": "voice"}
            ],
            "cut_time": 2.0,
        },
    )
    assert resp.status_code == 400


def test_redecode_run_cascades_to_following_chunks(tmp_path):
    """When the change affects the next chunk, redecode() reports the wider
    window and every re-decoded chunk's tokens are persisted."""
    start = NoteStartEvent(pitch=60, start_time=0.1, index=0, instrument="voice")
    end = NoteEndEvent(end_time=7.0, start_event=start)  # crosses into chunk 1
    model = make_model(num_chunks=3)
    model.redecode.return_value = ({0: [1, 2], 1: [3, 4]}, [start, end], 1)
    model.render_tokens.return_value = [{"index": 0, "label": "x"}]
    client = TestClient(create_app(model))
    job_id = _mint_job(client, tmp_path, num_chunks=3)

    resp = client.post(
        f"/redecode/{job_id}/chunk/0", json={"cut": 0, "instruments": ["voice"]}
    )
    assert resp.status_code == 200
    body = resp.json()
    # last_chunk == 1 of 3 → the replaced window runs to the start of chunk 2.
    assert body["seek"] == 0.0
    assert body["next_seek"] == 10.0
    assert body["redecoded_chunks"] == [0, 1]


def test_redecode_run_unknown_instrument_is_400(tmp_path):
    client = TestClient(
        create_app(make_model(num_chunks=1)), raise_server_exceptions=False
    )
    job_id = _mint_job(client, tmp_path, num_chunks=1)
    resp = client.post(
        f"/redecode/{job_id}/chunk/0", json={"cut": 0, "instruments": ["nope"]}
    )
    assert resp.status_code == 400


def test_redecode_run_bad_chunk_is_404(tmp_path):
    client = TestClient(
        create_app(make_model(num_chunks=1)), raise_server_exceptions=False
    )
    job_id = _mint_job(client, tmp_path, num_chunks=1)
    assert (
        client.post(f"/redecode/{job_id}/chunk/9", json={"cut": 0}).status_code == 404
    )


def test_export_midi_unknown_instrument_is_400():
    """A note naming an instrument with no GM program → 400, not 500."""
    model = make_model()
    model.events_to_midi_bytes.side_effect = ValueError("Unknown instrument name")
    client = TestClient(create_app(model), raise_server_exceptions=False)
    resp = client.post(
        "/export-midi",
        json={"notes": [{"pitch": 60, "start": 0.0, "end": 0.5, "instrument": "nope"}]},
    )
    assert resp.status_code == 400
