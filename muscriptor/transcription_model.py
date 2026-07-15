"""TranscriptionModel: main user-facing entry point."""

import contextlib
import io
import json
import math
import re
import sys
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from safetensors.torch import load_file

from muscriptor.events import (
    ChunkBoundary,
    NoteEndEvent,
    NoteStartEvent,
    ProgressEvent,
    decode_model_tokens,
)
from muscriptor.models.lm import LMModel, TorchAutocast
from muscriptor.utils.download import download_companion, download_if_necessary
from muscriptor.modules.conditioners import (
    MelSpectrogramConditioner,
    ClassConditioner,
    ConditioningProvider,
    ConditioningAttributes,
    WavCondition,
)
from muscriptor.tokenizer.mt3 import (
    MT3_FULL_PLUS_GROUP_NAMES,
    MT3Tokenizer,
    instrument_group_from_names,
)
from muscriptor.tokenizer.encode import encode_note_events
from muscriptor.tokenizer.notes import (
    DRUM_PROGRAM,
    Note,
    NoteEvent,
    TieNoteEvent,
    trim_overlapping_notes,
    validate_notes,
)
from muscriptor.utils.audio import load_audio, resample
from muscriptor.utils.midi import notes_to_midi


@contextlib.contextmanager
def _timed(label: str, store: list[tuple[str, float]] | None = None):
    """Print and (optionally) record how long a block of work takes."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    yield
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"[muscriptor] {label}: {dt:.2f}s", file=sys.stderr)
    if store is not None:
        store.append((label, dt))


# Published model variants live at hf://MuScriptor/muscriptor-<size>. A bare
# size keyword ("small"/"medium"/"large") resolves to the matching repo; the
# architecture is then read from that repo's config.json (see _resolve_config).
_HF_REPO_TEMPLATE = "hf://MuScriptor/muscriptor-{size}/model.safetensors"
_MODEL_SIZES = ("small", "medium", "large")
_DEFAULT_SIZE = "medium"


def _resolve_source(weights_path: str | Path | None) -> str | Path:
    """Map a --model value to a weights location.

    A size keyword ("small"/"medium"/"large") — or None, which defaults to ``medium`` — becomes the corresponding
    HuggingFace repo URL. Anything else (a local path, an ``hf://`` or ``http(s)://`` URL) is passed through as-is.
    """
    if weights_path is None:
        weights_path = _DEFAULT_SIZE
    if isinstance(weights_path, str) and weights_path in _MODEL_SIZES:
        return _HF_REPO_TEMPLATE.format(size=weights_path)
    return weights_path


_SAMPLE_RATE = 16000
# Must match the segment duration used during training / evaluation.
_SEGMENT_DURATION = 5.0

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def _pitch_name(pitch: int) -> str:
    """MIDI pitch → scientific note name, e.g. 60 → ``C4``."""
    if not 0 <= pitch <= 127:
        return str(pitch)
    return f"{_NOTE_NAMES[pitch % 12]}{pitch // 12 - 1}"


@dataclass
class _ModelConfig:
    dim: int
    num_heads: int
    num_layers: int
    card: int


# Per-variant configs, keyed by the size that appears in the HF repo name
# (muscriptor-<size>). Each published repo also ships these values in its
# config.json; this table is the fallback when no config.json is present.
_CONFIGS: dict[str, _ModelConfig] = {
    "large": _ModelConfig(dim=1536, num_heads=24, num_layers=48, card=1395),
    "medium": _ModelConfig(dim=1024, num_heads=16, num_layers=24, card=1395),
    "small": _ModelConfig(dim=768, num_heads=12, num_layers=14, card=1393),
}

_DEFAULT_CONFIG = _CONFIGS["large"]

# Legacy local checkpoints identified by the 8-hex tag in their filename,
# mapped to the equivalent variant config.
_LEGACY_CONFIGS: dict[str, _ModelConfig] = {
    "01684fbb": _CONFIGS["large"],
    "0ac4ce03": _CONFIGS["small"],
    "8f59580c": _CONFIGS["medium"],
    "e84904c4": _CONFIGS["large"],
}

_CONFIG_FILENAME = "config.json"
_CONFIG_FIELDS = ("dim", "num_heads", "num_layers", "card")


def _config_from_json(path: Path) -> _ModelConfig:
    """Read a _ModelConfig from a HuggingFace-style config.json."""
    data = json.loads(path.read_text())
    return _ModelConfig(**{field: data[field] for field in _CONFIG_FIELDS})


def _resolve_config(source: str | Path, weights_path: Path) -> _ModelConfig:
    """Determine the model architecture for a set of weights.

    Resolution order, most to least authoritative:
    1. ``config.json`` sitting next to the weights — the self-describing,
         HuggingFace-idiomatic source of truth (local dir or hf:// repo).
    2. the ``muscriptor-<size>`` segment of an ``hf://`` repo name.
    3. the legacy 8-hex tag embedded in a local checkpoint filename.
    """
    config_path = weights_path.parent / _CONFIG_FILENAME
    if not config_path.exists():
        fetched = download_companion(source, _CONFIG_FILENAME)
        if fetched is not None:
            config_path = fetched
    if config_path.exists():
        return _config_from_json(config_path)

    m = re.search(r"muscriptor-(large|medium|small)", str(source))
    if m:
        return _CONFIGS[m.group(1)]

    m = re.search(r"_([0-9a-f]{8})_", weights_path.name)
    if m and m.group(1) in _LEGACY_CONFIGS:
        return _LEGACY_CONFIGS[m.group(1)]
    return _DEFAULT_CONFIG


def _remap_single_codebook_keys(state_dict: dict) -> dict:
    """Adapt legacy multi-codebook checkpoints to the single-stream LMModel.

    Older checkpoints store the token embedding and output head as the first entry of an ``nn.ModuleList`` (``emb.0.*``
    / ``linears.0.*``). LMModel is single-stream, so those map to ``emb.*`` / ``linear.*``. Checkpoints with a second
    codebook (``emb.1.*`` etc.) are unsupported and rejected.
    """
    if any(k.startswith(("emb.1.", "linears.1.")) for k in state_dict):
        raise ValueError(
            "Checkpoint has more than one codebook (n_q > 1); "
            "only single-stream models are supported."
        )
    remapped = {}
    for key, value in state_dict.items():
        if key.startswith("emb.0."):
            key = "emb." + key[len("emb.0.") :]
        elif key.startswith("linears.0."):
            key = "linear." + key[len("linears.0.") :]
        remapped[key] = value
    return remapped


def _build_model(device: torch.device, cfg: _ModelConfig = _DEFAULT_CONFIG) -> LMModel:
    mel_cond = MelSpectrogramConditioner(
        output_dim=cfg.dim,
        device=device,
        sample_rate=_SAMPLE_RATE,
        n_fft=2048,
        frame_rate=100,
        n_mel_bins=512,
        log_scale=True,
        eps=1e-6,
        normalize_audio=False,
    )
    inst_cond = ClassConditioner(num_classes=1000, output_dim=cfg.dim, device=device)
    ds_cond = ClassConditioner(num_classes=4, output_dim=cfg.dim, device=device)

    condition_provider = ConditioningProvider(
        conditioners={
            "self_wav": mel_cond,
            "instrument_group": inst_cond,
            "dataset_name": ds_cond,
        },
        device=device,
    )

    autocast = None
    if device.type == "cuda":
        autocast = TorchAutocast(enabled=True, device_type="cuda", dtype=torch.float16)

    model = LMModel(
        condition_provider=condition_provider,
        card=cfg.card,
        dim=cfg.dim,
        num_heads=cfg.num_heads,
        hidden_scale=4,
        cfg_coef=1.0,
        autocast=autocast,
        # StreamingTransformer kwargs (forwarded via **kwargs)
        num_layers=cfg.num_layers,
        max_period=10000,
        device=device,
    )
    return model


def _build_instrument_for_program(tokenizer: MT3Tokenizer) -> Callable[[int], str]:
    """Map a decoded program int → human-readable instrument name.

    MT3_FULL_PLUS groups multiple GM programs together; the decoded program is always the first program of the group. We
    map that representative back to the readable group name.
    """
    group_map = tokenizer.group_program_map
    program_to_name: dict[int, str] = {}
    for name, gid in MT3_FULL_PLUS_GROUP_NAMES.items():
        if gid in group_map and group_map[gid]:
            program_to_name[group_map[gid][0]] = name

    def lookup(program: int) -> str:
        if program == DRUM_PROGRAM:
            return "drums"
        return program_to_name.get(program, f"program_{program}")

    return lookup


class TranscriptionModel:
    """Transcribes audio to MIDI using the muscriptor model.

    Example::

        from pathlib import Path

        model = TranscriptionModel.load_model()
        for event in model.transcribe("audio.wav"):
            print(event)

        Path("out.mid").write_bytes(model.transcribe_to_midi("audio.wav"))
    """

    # Public copies of the fixed audio geometry, so callers (the interactive
    # server) can map times ↔ chunk indices without importing module privates.
    SAMPLE_RATE = _SAMPLE_RATE
    SEGMENT_DURATION = _SEGMENT_DURATION

    def __init__(self, model: LMModel, tokenizer: MT3Tokenizer, device: torch.device):
        self._model = model
        self._tokenizer = tokenizer
        self._device = device
        self._instrument_for_program = _build_instrument_for_program(tokenizer)

    @classmethod
    def load_model(
        cls,
        weights_path: str | Path | None = None,
        device: str | torch.device | None = None,
    ) -> "TranscriptionModel":
        """Load model weights and return a ready-to-use TranscriptionModel.

        Args:
            weights_path: A size keyword (``"small"``/``"medium"``/``"large"``) selecting a published HuggingFace
                variant, a local safetensors
                path, an ``hf://`` or ``https://`` URL, or None.  If None, the
                default ``medium`` variant is downloaded from HuggingFace.
                Remote URLs are cached under ~/.cache/muscriptor/.
            device: Torch device to use. Defaults to CUDA if available.
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            device = torch.device(device)

        source = _resolve_source(weights_path)
        weights_path = download_if_necessary(source)
        model = _build_model(device, _resolve_config(source, weights_path))
        model.eval()

        state_dict = load_file(weights_path, device=str(device))
        state_dict = _remap_single_codebook_keys(state_dict)
        model.load_state_dict(state_dict)
        model.to(device)

        tokenizer = MT3Tokenizer(
            instrument_vocabulary="MT3_FULL_PLUS",
            max_shift_steps=1001,
        )

        return cls(model=model, tokenizer=tokenizer, device=device)

    # ------------------------------------------------------------------
    def transcribe(
        self,
        audio: str | Path | tuple[torch.Tensor, int],
        use_sampling: bool = False,
        temperature: float = 1.0,
        cfg_coef: float = 1.0,
        instruments: list[str] | None = None,
        batch_size: int | None = None,
        no_eos_is_ok: bool = True,
        beam_size: int = 1,
        token_sink: dict[int, list[int]] | None = None,
    ) -> Iterator[NoteStartEvent | NoteEndEvent | ProgressEvent]:
        """Transcribe audio into a stream of note events.

        See the README for full argument documentation and the streaming /
        chunk-ordering guarantees. The audio is split into 5-second chunks;
        within each chunk events arrive in temporal order, and all events
        from chunk N are yielded before any event from chunk N+1.

        ``instruments``, when given, is a hard constraint: every program/drum
        token outside the listed groups is masked out during generation, so
        no other instrument can appear in the output. Leave it unset to let
        the model decode whatever instruments it detects.

        Interleaved with the note events are coarse :class:`ProgressEvent`
        anchors (``completed`` of ``total`` chunks): one up front with
        ``completed == 0``, then one as each chunk finishes. Consumers that
        only care about notes can ignore them.

        If ``token_sink`` is given, it is populated as generation proceeds with
        ``chunk_index -> [raw token ids]`` (EOS excluded, tie-prologue included).
        This is what the interactive re-decode path replays as a forced prefix,
        so the caller can retain the exact tokens the model produced.
        """
        if batch_size is None:
            batch_size = 4 if self._device.type == "cuda" else 1

        # Exact names only here — the CLI resolves abbreviations before
        # calling in (resolve_instrument_names).
        instrument_group = (
            instrument_group_from_names(instruments) if instruments else None
        )
        forbidden_tokens = None
        if instruments:
            forbidden_tokens = torch.tensor(
                self._tokenizer.forbidden_token_ids(instruments),
                device=self._device,
                dtype=torch.long,
            )

        timings: list[tuple[str, float]] = []
        t_total = time.perf_counter()

        if isinstance(audio, tuple):
            tensor, sample_rate = audio
            with _timed("load audio", timings):
                wav = self._load_wav(tensor, sample_rate)
        else:
            with _timed("load audio", timings):
                wav = self._load_wav(audio, None)

        total_samples = wav.shape[-1]
        total_duration = total_samples / _SAMPLE_RATE

        segment_samples = int(_SEGMENT_DURATION * _SAMPLE_RATE)
        num_chunks = math.ceil(total_samples / segment_samples)
        max_gen_len = 2000
        print(
            f"[muscriptor] audio: {total_duration:.1f}s → {num_chunks} chunk(s) of {_SEGMENT_DURATION}s",
            file=sys.stderr,
        )

        with _timed("build conditions", timings):
            all_conditions: list[ConditioningAttributes] = []
            seek_times: list[float] = []
            for i in range(num_chunks):
                start = i * segment_samples
                chunk = wav[:, start : start + segment_samples]
                if chunk.shape[-1] < segment_samples:
                    chunk = F.pad(chunk, (0, segment_samples - chunk.shape[-1]))
                all_conditions.append(
                    self._build_conditions(chunk, instrument_group)[0]
                )
                seek_times.append(i * _SEGMENT_DURATION)

        t_gen = time.perf_counter()

        # Up-front anchor: tells consumers the total chunk count and gives them a
        # timing baseline (t0) for the first chunk, before any tokens are gen'd.
        yield ProgressEvent(completed=0, total=num_chunks)

        yield from decode_model_tokens(
            self._generate_token_stream(
                all_conditions,
                seek_times,
                batch_size,
                max_gen_len,
                use_sampling,
                temperature,
                cfg_coef,
                no_eos_is_ok,
                beam_size,
                token_sink,
                forbidden_tokens,
            ),
            self._tokenizer._vocab,
            self._instrument_for_program,
            frame_rate=self._tokenizer.frame_rate,
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        print(
            f"[muscriptor] generate total: {time.perf_counter() - t_gen:.2f}s",
            file=sys.stderr,
        )
        print(
            f"[muscriptor] transcribe total: {time.perf_counter() - t_total:.2f}s "
            f"({total_duration:.1f}s audio)",
            file=sys.stderr,
        )

    # ------------------------------------------------------------------
    def _generate_token_stream(
        self,
        all_conditions: list[ConditioningAttributes],
        seek_times: list[float],
        batch_size: int,
        max_gen_len: int,
        use_sampling: bool,
        temperature: float,
        cfg_coef: float,
        no_eos_is_ok: bool,
        beam_size: int = 1,
        token_sink: dict[int, list[int]] | None = None,
        forbidden_tokens: torch.Tensor | None = None,
    ) -> Iterator[int | ChunkBoundary | ProgressEvent]:
        """Generate tokens and yield them per chunk, as soon as they are ready.

        The model emits one token per chunk per timestep across the batch, but
        the decoder consumes whole chunks in order. So within each batch we
        stream the first chunk's tokens live as they are generated and buffer
        the others; once the first chunk hits EOS we flush the next chunk's
        buffered tokens and stream it live, and so on. EOS (and anything after
        it) is dropped.
        """
        eos_id = self._tokenizer.eos_id
        num_chunks = len(seek_times)

        def boundary(chunk_index: int) -> ChunkBoundary:
            next_seek_time = (
                seek_times[chunk_index + 1] if chunk_index + 1 < num_chunks else None
            )
            return ChunkBoundary(seek_times[chunk_index], next_seek_time)

        for batch_start in range(0, num_chunks, batch_size):
            batch_conditions = all_conditions[batch_start : batch_start + batch_size]
            n = len(batch_conditions)
            buffers: list[list[int]] = [[] for _ in range(n)]
            done = [False] * n
            active = 0  # within-batch index of the chunk streaming live

            # The first chunk in the batch streams live from the start.
            yield boundary(batch_start)

            for step in self._model.generate(
                conditions=batch_conditions,
                max_gen_len=max_gen_len,
                use_sampling=use_sampling,
                temp=temperature,
                top_k=0,
                top_p=0.0,
                cfg_coef=cfg_coef,
                early_stop_on_token=eos_id,
                beam_size=beam_size,
                forbidden_tokens=forbidden_tokens,
            ):
                row = step.tolist()  # one token per chunk: [n]
                for j in range(n):
                    if done[j]:
                        continue
                    tok = row[j]
                    if tok == eos_id:
                        done[j] = True
                    else:
                        # Retain the exact tokens per chunk (EOS excluded) so the
                        # interactive re-decode can force them as a prefix.
                        if token_sink is not None:
                            token_sink.setdefault(batch_start + j, []).append(tok)
                        if j == active:
                            yield tok
                        else:
                            buffers[j].append(tok)
                # When the live chunk finishes, flush and stream the next one(s).
                while active < n and done[active]:
                    active += 1
                    if active < n:
                        yield boundary(batch_start + active)
                        yield from buffers[active]
                        buffers[active] = []

            # Any chunk still open never emitted EOS within max_gen_len.
            for j in range(active, n):
                if not done[j]:
                    chunk_index = batch_start + j
                    msg = (
                        f"chunk {chunk_index} (seek={seek_times[chunk_index]:.1f}s) "
                        f"did not emit EOS within {max_gen_len} tokens"
                    )
                    if no_eos_is_ok:
                        warnings.warn(msg, RuntimeWarning, stacklevel=2)
                    else:
                        raise RuntimeError(
                            msg + " (this is only raised under --strict-eos)"
                        )
                # The live (active) chunk has already streamed; emit the rest.
                if j != active:
                    yield boundary(batch_start + j)
                    yield from buffers[j]

            # This batch's chunks are fully generated: emit a completion anchor.
            # (batch_size=1 on the web path => one event per chunk.) The event
            # trails the chunk's tokens, so by the time it surfaces from
            # decode_model_tokens all of that chunk's notes have been yielded.
            yield ProgressEvent(completed=batch_start + n, total=num_chunks)

    # ------------------------------------------------------------------
    # Interactive re-decoding
    # ------------------------------------------------------------------
    def load_wav(self, audio: str | Path | tuple[torch.Tensor, int]) -> torch.Tensor:
        """Public wrapper: mono 16 kHz waveform ``[1, T]`` for ``audio``.

        Accepts a path or an in-memory ``(tensor, sample_rate)`` tuple — the
        same inputs as :meth:`transcribe`. Callers can cache the returned
        waveform and hand it back to :meth:`redecode_chunk`.
        """
        if isinstance(audio, tuple):
            tensor, sample_rate = audio
            return self._load_wav(tensor, sample_rate)
        return self._load_wav(audio, None)

    def num_chunks(self, total_samples: int) -> int:
        """How many fixed 5-second chunks ``total_samples`` splits into."""
        segment_samples = int(_SEGMENT_DURATION * _SAMPLE_RATE)
        return math.ceil(total_samples / segment_samples)

    def render_tokens(self, tokens: list[int], seek_time: float) -> list[dict]:
        """Annotate a chunk's raw token ids for the token-inspector UI.

        Returns one dict per token: ``index`` (position in the chunk),
        ``id`` (vocab index), ``type``/``value`` (decoded :class:`Event`), a
        human ``label``, and ``time`` — the absolute time in seconds the decode
        state machine is at when this token is emitted (advanced by ``shift``
        tokens), so the UI can line tokens up with the piano roll.
        """
        vocab = self._tokenizer._vocab
        frame_rate = self._tokenizer.frame_rate
        start_tick = round(seek_time * frame_rate)
        tick = start_tick
        out: list[dict] = []
        for i, tid in enumerate(tokens):
            event = vocab[tid]
            if event.type == "shift" and event.value > 0:
                tick = start_tick + event.value
            out.append(
                {
                    "index": i,
                    "id": tid,
                    "type": event.type,
                    "value": event.value,
                    "label": self._token_label(event),
                    "time": tick / frame_rate,
                }
            )
        return out

    def _token_label(self, event) -> str:
        """Short human label for one decoded :class:`Event`."""
        etype, value = event.type, event.value
        if etype == "shift":
            return f"shift +{value}"
        if etype == "program":
            return f"program {value} · {self._instrument_for_program(value)}"
        if etype == "pitch":
            return f"pitch {value} · {_pitch_name(value)}"
        if etype == "velocity":
            return "note-on" if value else "note-off"
        if etype == "drum":
            return f"drum {value} · {_pitch_name(value)}"
        if etype == "tie":
            return "tie"
        return etype

    def _chunk_window(
        self, chunk_index: int, total_chunks: int
    ) -> tuple[float, float | None]:
        """(seek, next_seek) times bounding a chunk; next is None for the last."""
        seek = chunk_index * _SEGMENT_DURATION
        next_seek = (
            (chunk_index + 1) * _SEGMENT_DURATION
            if chunk_index + 1 < total_chunks
            else None
        )
        return seek, next_seek

    @torch.no_grad()
    def _generate_chunk_tokens(
        self,
        wav: torch.Tensor,
        chunk_index: int,
        prompt_tokens: list[int],
        instruments: list[str] | None,
        use_sampling: bool = False,
        temperature: float = 1.0,
        cfg_coef: float = 1.0,
        max_gen_len: int = 2000,
    ) -> list[int]:
        """Generate one chunk's tokens (EOS excluded), forcing ``prompt_tokens``.

        The chunk's audio is conditioned on ``instruments`` (None = the model's
        own choice); ``prompt_tokens`` is kept verbatim and generation continues
        from there. Pure generation — no note decoding.
        """
        segment_samples = int(_SEGMENT_DURATION * _SAMPLE_RATE)
        start = chunk_index * segment_samples
        chunk = wav[:, start : start + segment_samples].to(self._device)
        if chunk.shape[-1] < segment_samples:
            chunk = F.pad(chunk, (0, segment_samples - chunk.shape[-1]))

        instrument_group = (
            instrument_group_from_names(instruments) if instruments else None
        )
        conditions = self._build_conditions(chunk, instrument_group)

        prompt = None
        if prompt_tokens:
            prompt = torch.tensor(
                [prompt_tokens], dtype=torch.long, device=self._device
            )

        eos_id = self._tokenizer.eos_id
        tokens: list[int] = []
        for step in self._model.generate(
            prompt=prompt,
            conditions=conditions,
            max_gen_len=max_gen_len,
            use_sampling=use_sampling,
            temp=temperature,
            top_k=0,
            top_p=0.0,
            cfg_coef=cfg_coef,
            early_stop_on_token=eos_id,
            beam_size=1,
        ):
            tok = int(step[0].item())
            if tok == eos_id:
                break
            tokens.append(tok)
        return tokens

    def _decode_chunks(
        self,
        tokens_by_chunk: dict[int, list[int]],
        order: list[int],
        total_chunks: int,
    ) -> list[NoteStartEvent | NoteEndEvent]:
        """Decode the given chunks, in ``order``, as one continuous stream so notes sustained across chunk boundaries
        reconstruct correctly (the tie prologue of chunk N+1 is threaded against chunk N's still-open notes).
        ``total_chunks`` is the piece's chunk count, used for each chunk's real next-seek (so only the true
        final chunk gets the min-duration fallback).
        """
        stream: list = []
        for c in order:
            seek, next_seek = self._chunk_window(c, total_chunks)
            stream.append(ChunkBoundary(seek, next_seek))
            stream.extend(tokens_by_chunk[c])
        events = list(
            decode_model_tokens(
                iter(stream),
                self._tokenizer._vocab,
                self._instrument_for_program,
                frame_rate=self._tokenizer.frame_rate,
            )
        )
        return [e for e in events if isinstance(e, (NoteStartEvent, NoteEndEvent))]

    @torch.no_grad()
    def redecode_chunk(
        self,
        wav: torch.Tensor,
        chunk_index: int,
        prompt_tokens: list[int],
        instruments: list[str] | None = None,
        use_sampling: bool = False,
        temperature: float = 1.0,
        cfg_coef: float = 1.0,
        max_gen_len: int = 2000,
    ) -> tuple[list[int], list[NoteStartEvent | NoteEndEvent]]:
        """Re-decode a single 5-second chunk from a forced token prefix.

        ``prompt_tokens`` (a prefix of the chunk's original token list) is kept
        verbatim; generation continues from there under ``instruments`` as the
        new conditioning, so the tail of the chunk is re-rolled as the chosen
        instrument. Returns the full new token list (prefix + regenerated,
        EOS excluded) and the decoded note events for the chunk — every note's
        onset lands inside this chunk's time window, so the caller can splice
        them in by replacing that window.
        """
        total_chunks = self.num_chunks(wav.shape[-1])
        if not 0 <= chunk_index < total_chunks:
            raise ValueError(
                f"chunk_index {chunk_index} out of range [0, {total_chunks})"
            )
        seek_time, next_seek_time = self._chunk_window(chunk_index, total_chunks)
        tokens = self._generate_chunk_tokens(
            wav,
            chunk_index,
            prompt_tokens,
            instruments,
            use_sampling,
            temperature,
            cfg_coef,
            max_gen_len,
        )
        events = list(
            decode_model_tokens(
                iter([ChunkBoundary(seek_time, next_seek_time), *tokens]),
                self._tokenizer._vocab,
                self._instrument_for_program,
                frame_rate=self._tokenizer.frame_rate,
            )
        )
        note_events = [
            e for e in events if isinstance(e, (NoteStartEvent, NoteEndEvent))
        ]
        return tokens, note_events

    def sustained_set(self, tokens: list[int]) -> set[tuple[int, int]]:
        """(program, pitch) pairs left sounding at the end of a chunk's tokens.

        These are exactly the notes that carry across the chunk boundary via the
        next chunk's tie prologue, so comparing this set before/after a re-decode
        tells whether the change affects the following chunk. Notes that only
        pass *through* a chunk (onset in an earlier chunk, never re-onset here)
        aren't counted — they don't change when this chunk is re-decoded.
        """
        vocab = self._tokenizer._vocab
        open_set: set[tuple[int, int]] = set()
        program_state: int | None = None
        velocity_state: int | None = None
        in_prologue = True
        for tid in tokens:
            event = vocab[tid]
            etype = event.type
            if in_prologue:
                # Skip the tie prologue: it lists notes sustained *into* this
                # chunk, which we don't attribute to this chunk's own decode.
                if etype in ("tie", "shift"):
                    in_prologue = False
                    if etype == "shift":
                        continue
                else:
                    continue
            if etype == "program":
                program_state = event.value
            elif etype == "velocity":
                velocity_state = event.value
            elif (
                etype == "pitch"
                and program_state is not None
                and velocity_state is not None
            ):
                key = (program_state, event.value)
                if velocity_state > 0:
                    open_set.add(key)
                else:
                    open_set.discard(key)
            # drums are instantaneous — they never sustain across a boundary.
        return open_set

    def notes_to_prefix_tokens(
        self,
        notes,
        chunk_index: int,
        total_chunks: int,
        cut_time: float | None,
    ) -> list[int]:
        """Encode edited piano-roll notes into a forced token prefix for a chunk.

        Builds chunk ``chunk_index``'s token stream from ``notes`` (the current,
        possibly edited roll — each item exposing ``pitch``/``start``/``end``/
        ``instrument``) up to ``cut_time`` seconds, so an interactive re-decode
        continues from what the user actually has on screen rather than from the
        model's original, now-stale tokens.

        Notes sustained into the chunk (onset before its seek, still sounding at
        it) form the tie prologue; onsets in ``[seek, cut_time)`` become
        note-ons, and their offsets become note-offs only when they too fall
        before ``cut_time`` — a note still sounding at the cut is left open for
        the regenerated tail to release. Returns an empty prefix when
        ``cut_time`` is at or before the chunk start (nothing kept, so the model
        regenerates the whole chunk).
        """
        seek, _ = self._chunk_window(chunk_index, total_chunks)
        if cut_time is None or cut_time <= seek:
            return []
        note_events: list[NoteEvent] = []
        tie_note_events: list[TieNoteEvent] = []
        for n in notes:
            is_drum = n.instrument == "drums"
            program = (
                DRUM_PROGRAM if is_drum else self._program_for_instrument(n.instrument)
            )
            onset = float(n.start)
            offset = float(n.end)
            if is_drum:
                # Drums are instantaneous — a hit counts only if it lands before
                # the cut (there is no offset to carry).
                if seek <= onset < cut_time:
                    note_events.append(
                        NoteEvent(
                            is_drum=True,
                            program=DRUM_PROGRAM,
                            time=onset,
                            velocity=1,
                            pitch=n.pitch,
                        )
                    )
                continue
            if onset < seek < offset:
                # Sustained in from an earlier chunk → tie prologue. Emit its
                # release only if it happens before the cut; otherwise leave it
                # open for the regenerated tail.
                tie_note_events.append(TieNoteEvent(program=program, pitch=n.pitch))
                if offset < cut_time:
                    note_events.append(
                        NoteEvent(
                            is_drum=False,
                            program=program,
                            time=offset,
                            velocity=0,
                            pitch=n.pitch,
                        )
                    )
            elif seek <= onset < cut_time:
                note_events.append(
                    NoteEvent(
                        is_drum=False,
                        program=program,
                        time=onset,
                        velocity=1,
                        pitch=n.pitch,
                    )
                )
                if offset < cut_time:
                    note_events.append(
                        NoteEvent(
                            is_drum=False,
                            program=program,
                            time=offset,
                            velocity=0,
                            pitch=n.pitch,
                        )
                    )
        return encode_note_events(
            note_events,
            self._tokenizer.max_shift_steps,
            tie_note_events=tie_note_events,
            start_time=seek,
            frame_rate=self._tokenizer.frame_rate,
        )

    @torch.no_grad()
    def redecode(
        self,
        wav: torch.Tensor,
        start_chunk: int,
        prompt_tokens: list[int],
        instruments: list[str] | None,
        prior_tokens: dict[int, list[int]],
        use_sampling: bool = False,
        temperature: float = 1.0,
        cfg_coef: float = 1.0,
    ) -> tuple[dict[int, list[int]], list[NoteStartEvent | NoteEndEvent], int]:
        """Re-decode from ``start_chunk``, cascading only as far as the change actually propagates.

        ``start_chunk`` is regenerated from ``prompt_tokens`` under
        ``instruments``. If that changes the set of notes sustained across its
        end boundary (compared with ``prior_tokens``), the *following* chunk is
        affected — so it is re-decoded too (fully, under the same
        ``instruments``), and so on, until a chunk's boundary sustained-set is
        unchanged (the effect has died out) or the piece ends. A change that
        doesn't cross the boundary re-decodes just the one chunk.

        Returns ``(new_tokens_by_chunk, note_events, last_chunk)`` — the note
        events span [start_chunk, last_chunk]'s time window, decoded as one
        stream so cross-boundary sustains are correct.
        """
        total_chunks = self.num_chunks(wav.shape[-1])
        if not 0 <= start_chunk < total_chunks:
            raise ValueError(
                f"start_chunk {start_chunk} out of range [0, {total_chunks})"
            )

        new_tokens: dict[int, list[int]] = {}
        idx = start_chunk
        prompt = prompt_tokens
        while idx < total_chunks:
            tokens = self._generate_chunk_tokens(
                wav, idx, prompt, instruments, use_sampling, temperature, cfg_coef
            )
            new_tokens[idx] = tokens
            affects_next = self.sustained_set(tokens) != self.sustained_set(
                prior_tokens.get(idx, [])
            )
            last_chunk = idx
            idx += 1
            prompt = []  # only start_chunk keeps a forced prefix
            if not affects_next:
                break

        # Decode [start_chunk, last_chunk] as one stream. If the range doesn't
        # reach the end of the piece, append the following chunk's *existing*
        # tokens as a read-only "closing" chunk: its tie prologue closes any note
        # still sounding at last_chunk's boundary at the right time, instead of
        # the min-duration fallback a truncated final chunk would apply. Then keep
        # only notes whose onset lands in the replaced window [start, window_end).
        _, window_end = self._chunk_window(last_chunk, total_chunks)
        order = list(range(start_chunk, last_chunk + 1))
        decode_tokens = dict(new_tokens)
        if window_end is not None:
            closing = last_chunk + 1
            decode_tokens[closing] = prior_tokens.get(closing, [])
            order.append(closing)
        events = self._decode_chunks(decode_tokens, order, total_chunks)
        if window_end is not None:
            events = [
                e
                for e in events
                if (e if isinstance(e, NoteStartEvent) else e.start_event).start_time
                < window_end
            ]
        return new_tokens, events, last_chunk

    # ------------------------------------------------------------------
    def transcribe_to_midi(
        self,
        audio: str | Path | tuple[torch.Tensor, int],
        use_sampling: bool = False,
        temperature: float = 1.0,
        cfg_coef: float = 1.0,
        instruments: list[str] | None = None,
        batch_size: int | None = None,
        no_eos_is_ok: bool = True,
        beam_size: int = 1,
    ) -> bytes:
        """Same as :meth:`transcribe` but returns a MIDI file as bytes."""
        events = self.transcribe(
            audio,
            use_sampling=use_sampling,
            temperature=temperature,
            cfg_coef=cfg_coef,
            instruments=instruments,
            batch_size=batch_size,
            no_eos_is_ok=no_eos_is_ok,
            beam_size=beam_size,
        )
        return self.events_to_midi_bytes(events)

    def events_to_midi_bytes(
        self, events: Iterator[NoteStartEvent | NoteEndEvent | ProgressEvent]
    ) -> bytes:
        """Reassemble Notes from a NoteStart/NoteEnd stream and serialize MIDI.

        Shared by :meth:`transcribe_to_midi` and the HTTP server, so the MIDI
        bytes are identical regardless of how the events were obtained.
        """
        notes: list[Note] = []
        open_notes: dict[int, Note] = {}
        program_names: dict[int, str] = {}
        for ev in events:
            if isinstance(ev, ProgressEvent):
                continue
            if isinstance(ev, NoteStartEvent):
                is_drum = ev.instrument == "drums"
                program = (
                    DRUM_PROGRAM
                    if is_drum
                    else self._program_for_instrument(ev.instrument)
                )
                program_names[program] = ev.instrument.replace("_", " ")
                note = Note(
                    is_drum=is_drum,
                    program=program,
                    onset=ev.start_time,
                    offset=ev.start_time,  # patched on NoteEndEvent
                    pitch=ev.pitch,
                )
                open_notes[ev.index] = note
            else:  # NoteEndEvent
                note = open_notes.pop(ev.start_event_index)
                note.offset = ev.end_time
                notes.append(note)

        # Match the legacy decoder's note-cleanup pass so the MIDI bytes
        # don't drift from earlier reference outputs.
        notes = validate_notes(notes, fix=True)
        notes = trim_overlapping_notes(notes, sort=True)
        midi = notes_to_midi(notes, program_names=program_names)
        buf = io.BytesIO()
        midi.save(file=buf)
        return buf.getvalue()

    def _program_for_instrument(self, instrument: str) -> int:
        """Inverse of `_instrument_for_program` for non-drum instruments."""
        if not hasattr(self, "_inst_to_program"):
            group_map = self._tokenizer.group_program_map
            self._inst_to_program = {
                name: group_map[gid][0]
                for name, gid in MT3_FULL_PLUS_GROUP_NAMES.items()
                if gid in group_map and group_map[gid]
            }
        if instrument in self._inst_to_program:
            return self._inst_to_program[instrument]
        # fallback for unknown names like "program_42"
        if instrument.startswith("program_"):
            return int(instrument.removeprefix("program_"))
        raise ValueError(f"Unknown instrument name: {instrument!r}")

    # ------------------------------------------------------------------
    def _load_wav(
        self, audio: str | Path | torch.Tensor, sample_rate: int | None
    ) -> torch.Tensor:
        """Return mono float32 waveform at 16 kHz, shape [1, T]."""
        if isinstance(audio, (str, Path)):
            wav = load_audio(audio, target_sr=_SAMPLE_RATE)
        else:
            wav = audio.float()
            if wav.dim() == 1:
                wav = wav.unsqueeze(0)
            if wav.dim() == 3:
                wav = wav.squeeze(0)
            if wav.shape[0] > 1:
                wav = wav.mean(0, keepdim=True)
            if sample_rate is not None and sample_rate != _SAMPLE_RATE:
                wav = resample(wav, sample_rate, _SAMPLE_RATE)
        return wav.to(self._device)

    def _build_conditions(
        self,
        wav: torch.Tensor,
        instrument_group: str | None = None,
    ) -> list[ConditioningAttributes]:
        """Build a single-element list of ConditioningAttributes for one 5-second chunk."""
        T = wav.shape[-1]
        wav_3d = wav.unsqueeze(0)  # [1, 1, T]
        length = torch.tensor([T], device=self._device)
        wav_cond = WavCondition(
            wav=wav_3d,
            length=length,
            sample_rate=[_SAMPLE_RATE],
            path=[None],
            seek_time=[0.0],
        )
        return [
            ConditioningAttributes(
                wav={"self_wav": wav_cond},
                text={
                    "instrument_group": instrument_group,
                    # Always unconditional on dataset: the null/pad class.
                    "dataset_name": None,
                },
            )
        ]
