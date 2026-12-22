"""Microphone in (faster-whisper), voice out (Kokoro or Piper, with Windows SAPI fallback).

All heavy imports are lazy so the rest of the app, and the tests, work without
audio packages installed.
"""
from __future__ import annotations

import threading
from pathlib import Path

SAMPLE_RATE = 16000


class Recorder:
    """Push-to-talk recorder: start() then stop() returns float32 mono audio."""

    def __init__(self):
        self._chunks: list = []
        self._stream = None

    def start(self) -> None:
        import sounddevice as sd

        self._chunks = []

        def callback(indata, frames, time_info, status):
            self._chunks.append(indata.copy())

        self._stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                      callback=callback)
        self._stream.start()

    def stop(self):
        import numpy as np

        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if not self._chunks:
            return np.zeros(0, dtype="float32")
        return np.concatenate(self._chunks).reshape(-1)


class Transcriber:
    # words Whisper should expect, so "draw a cat" doesn't become "Crockett"
    HINT = ("Days, Claude, Spotify, Chrome, whiteboard. Click it, open it, draw a cat, "
            "explain this, private mode on.")

    def __init__(self, model_size: str = "small", language: str = ""):
        self.model_size = model_size
        self.language = language or None
        self._model = None
        self._lock = threading.Lock()

    def load(self) -> None:
        with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")

    def transcribe(self, audio) -> str:
        if audio is None or len(audio) < SAMPLE_RATE * 0.3:
            return ""
        self.load()
        segments, _info = self._model.transcribe(
            audio, language=self.language, vad_filter=True, beam_size=2,
            condition_on_previous_text=False, initial_prompt=self.HINT,
        )
        return " ".join(seg.text.strip() for seg in segments).strip()


class NullSpeaker:
    name = "none"

    def speak(self, text: str) -> None:
        pass

    def stop(self) -> None:
        pass


class PiperSpeaker:
    name = "piper"

    # gap after each sentence and lead-in before the first, in seconds
    SENTENCE_PAUSE = 0.18
    LEAD_IN = 0.05

    def __init__(self, voice: str):
        if not voice or not Path(voice).exists():
            raise RuntimeError("Piper voice file not found (set piper_voice to the .onnx path)")
        self.voice_path = voice
        self._voice = None
        self._load_lock = threading.Lock()
        self._lock = threading.Lock()
        self._stream = None
        self._stopped = threading.Event()

    def _get_voice(self):
        # Load the model once and keep it; spawning piper per sentence caused gaps.
        with self._load_lock:
            if self._voice is None:
                from piper import PiperVoice

                self._voice = PiperVoice.load(self.voice_path)
            return self._voice

    def _synthesize(self, text: str):
        import numpy as np
        from piper import SynthesisConfig

        voice = self._get_voice()
        cfg = SynthesisConfig(length_scale=1.0, noise_scale=0.667, noise_w_scale=0.8)
        rate = voice.config.sample_rate
        parts = []
        for chunk in voice.synthesize(text, syn_config=cfg):
            rate = chunk.sample_rate
            parts.append(chunk.audio_float_array.astype("float32"))
        if not parts:
            return np.zeros(0, dtype="float32"), rate
        return self._finish(np.concatenate(parts), rate)

    def _finish(self, audio, rate: int):
        import numpy as np

        audio = np.asarray(audio, dtype="float32").reshape(-1).copy()
        if not len(audio):
            return audio, rate
        # short fades so sentence edges don't click
        fade = min(len(audio) // 4, int(rate * 0.008))
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, dtype="float32")
            audio[:fade] *= ramp
            audio[-fade:] *= ramp[::-1]
        pause = np.zeros(int(rate * self.SENTENCE_PAUSE), dtype="float32")
        return np.concatenate([audio, pause]), rate

    def _open_stream(self, rate: int):
        import sounddevice as sd

        if self._stream is not None and self._stream.samplerate == rate and self._stream.active:
            return self._stream
        self._close_stream()
        # one long-lived stream: no device open/close per sentence (that clipped endings)
        self._stream = sd.OutputStream(samplerate=rate, channels=1, dtype="float32",
                                       latency="high")
        self._stream.start()
        import numpy as np

        self._stream.write(np.zeros(int(rate * self.LEAD_IN), dtype="float32"))
        return self._stream

    def _close_stream(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.abort()
                stream.close()
            except Exception:
                pass

    def speak(self, text: str) -> None:
        text = clean_for_speech(text)
        if not text:
            return
        self._stopped.clear()
        audio, rate = self._synthesize(text)
        if self._stopped.is_set() or not len(audio):
            return
        with self._lock:
            stream = self._open_stream(rate)
            block = int(rate * 0.1)
            for i in range(0, len(audio), block):
                if self._stopped.is_set():
                    return
                stream.write(audio[i:i + block])

    def stop(self) -> None:
        self._stopped.set()
        self._close_stream()


class KokoroSpeaker(PiperSpeaker):
    """Kokoro-82M: much more natural than Piper, still fast on CPU."""

    name = "kokoro"

    def __init__(self, model: str, voices: str, voice: str = "af_heart",
                 speed: float = 1.0, lang: str = "en-us"):
        for path in (model, voices):
            if not path or not Path(path).exists():
                raise RuntimeError(f"Kokoro file not found: {path}")
        super().__init__(model)
        self.voices_path = voices
        self.voice_name = voice
        self.speed = speed
        self.lang = lang

    def _get_voice(self):
        with self._load_lock:
            if self._voice is None:
                from kokoro_onnx import Kokoro

                self._voice = Kokoro(self.voice_path, self.voices_path)
            return self._voice

    def _synthesize(self, text: str):
        samples, rate = self._get_voice().create(
            text, voice=self.voice_name, speed=self.speed, lang=self.lang)
        return self._finish(samples, rate)


class SapiSpeaker:
    """Built-in Windows voices through pyttsx3.  Robotic, but zero setup."""

    name = "sapi"

    def __init__(self):
        import pyttsx3  # noqa: F401  (fail early if missing)

        self._engine = None
        self._lock = threading.Lock()

    def speak(self, text: str) -> None:
        import pyttsx3

        with self._lock:
            self._engine = pyttsx3.init()
            try:
                self._engine.say(text)
                self._engine.runAndWait()
            finally:
                self._engine = None

    def stop(self) -> None:
        engine = self._engine
        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass


def make_speaker(engine: str, piper_voice: str, kokoro: dict | None = None):
    """Pick a voice engine; returns (speaker, note about what happened)."""
    engine = (engine or "auto").lower()
    if engine == "none":
        return NullSpeaker(), "voice output off"
    if engine in ("auto", "kokoro") and kokoro and kokoro.get("model"):
        try:
            import kokoro_onnx  # noqa: F401

            sp = KokoroSpeaker(kokoro["model"], kokoro.get("voices", ""),
                               kokoro.get("voice") or "af_heart",
                               float(kokoro.get("speed") or 1.0))
            return sp, f"using Kokoro ({sp.voice_name})"
        except Exception as exc:
            if engine == "kokoro":
                return NullSpeaker(), f"Kokoro unavailable: {exc}"
    if engine in ("auto", "piper"):
        try:
            return PiperSpeaker(piper_voice), "using Piper"
        except Exception as exc:
            if engine == "piper":
                return NullSpeaker(), f"Piper unavailable: {exc}"
    try:
        return SapiSpeaker(), "using Windows voice (SAPI)"
    except Exception as exc:
        return NullSpeaker(), f"no voice engine available: {exc}"


def clean_for_speech(text: str) -> str:
    """Drop emojis, markdown and symbols so the voice doesn't read them out."""
    import re
    import unicodedata

    text = re.sub(r"```.*?```", " ", text, flags=re.S)          # code blocks
    text = re.sub(r"`([^`]*)`", r"\1", text)                    # inline code
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)      # links/images
    text = re.sub(r"https?://\S+", " ", text)                   # bare URLs
    text = re.sub(r"^\s{0,3}(#{1,6}|>|[-*+]|\d+[.)])\s+", "", text, flags=re.M)  # headings, lists
    text = re.sub(r"[*_~#|]+", " ", text)                       # emphasis, tables
    text = re.sub(r"\s+[-–—]+\s+", ", ", text)                  # dashes -> pause
    kept = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat == "So" or cat == "Cs" or cat == "Co":             # emoji & pictographs
            continue
        if ch in "‍️︎⃣" or 0x1F3FB <= ord(ch) <= 0x1F3FF:
            continue                                              # joiners, variation, skin tones
        kept.append(ch)
    text = "".join(kept)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"([,.!?;:])[,.!?;:]+", r"\1", text)      # "Done!." -> "Done!"
    return re.sub(r"\s+", " ", text).strip()


def sentences(text: str) -> list[str]:
    """Split text for speaking one piece at a time (stops faster on Esc)."""
    import re

    parts = re.split(r"(?<=[.!?])\s+", clean_for_speech(text))
    return [p for p in parts if re.search(r"\w", p)]
