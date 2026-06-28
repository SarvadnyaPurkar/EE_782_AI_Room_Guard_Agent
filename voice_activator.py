#!/usr/bin/env python3
"""
voice_activator.py (sounddevice backend) — improved matching & debug

Usage examples:
  # Fast test (single repeat, no TTS)
  python voice_activator.py --standalone --repeats 1 --no-tts

  # Regular mode with fuzzy matching
  python voice_activator.py --standalone --fuzzy-threshold 0.5

Install:
  pip install SoundDevice soundfile numpy SpeechRecognition pyttsx3
  # optional: pip install -U openai-whisper
"""

import argparse
import json
import logging
import os
import queue
import threading
import time
import re
from datetime import datetime
from typing import Callable, List, Optional

# optional ASR / TTS / audio libs
try:
    import speech_recognition as sr
except Exception:
    sr = None

try:
    import pyttsx3
except Exception:
    pyttsx3 = None

try:
    import sounddevice as sd
    import numpy as np
    import soundfile as sf
    SD_AVAILABLE = True
except Exception:
    sd = None
    np = None
    sf = None
    SD_AVAILABLE = False

WHISPER_AVAILABLE = False
try:
    import whisper  # type: ignore
    WHISPER_AVAILABLE = True
except Exception:
    WHISPER_AVAILABLE = False

# --- Logging / folders ----------------------------------------------------
ROOT = os.path.abspath(os.path.dirname(__file__))
LOG_DIR = os.path.join(ROOT, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
EVENTS_PATH = os.path.join(LOG_DIR, "events.jsonl")

logger = logging.getLogger("voice_activator")
logger.setLevel(logging.DEBUG)
fh = logging.FileHandler(os.path.join(LOG_DIR, "guard.log"))
fh.setLevel(logging.DEBUG)
ch = logging.StreamHandler()
ch.setLevel(logging.INFO)
fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
fh.setFormatter(fmt)
ch.setFormatter(fmt)
# Avoid duplicate handlers if reloaded
if not logger.handlers:
    logger.addHandler(fh)
    logger.addHandler(ch)
else:
    # ensure our handlers are present
    logger.handlers = [h for h in logger.handlers if isinstance(h, logging.Handler)]
    logger.addHandler(fh)
    logger.addHandler(ch)


def _log_event(event: dict):
    event.setdefault("timestamp", datetime.utcnow().isoformat() + "Z")
    try:
        with open(EVENTS_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
        logger.debug("Logged event: %s", event)
    except Exception:
        logger.exception("Failed to write event: %s", event)


# --- Helpers: text normalization & fuzzy ----------------------------------
_token_re = re.compile(r"[a-z0-9']+")

def _tokens(text: str) -> List[str]:
    return _token_re.findall(text.lower())

def _jaccard(a: str, b: str) -> float:
    ta = set(_tokens(a))
    tb = set(_tokens(b))
    if not ta and not tb:
        return 0.0
    inter = ta.intersection(tb)
    union = ta.union(tb)
    return len(inter) / len(union) if union else 0.0

# --- VoiceActivator -------------------------------------------------------
class VoiceActivator:
    def __init__(
        self,
        activation_phrases: Optional[List[str]] = None,
        deactivation_phrases: Optional[List[str]] = None,
        asr_backend: str = "speech_recognition",
        required_repeats: int = 2,
        debounce_window: float = 5.0,
        chunk_duration: float = 4.0,
        tts_confirm: bool = True,
        sd_device: Optional[int] = None,
        sample_rate: int = 16000,
        fuzzy_threshold: float = 0.5,
    ):
        self.activation_phrases = [p.lower() for p in (activation_phrases or ["guard my room", "start guarding"])]
        self.deactivation_phrases = [p.lower() for p in (deactivation_phrases or ["stop guarding", "disarm"])]
        self.asr_backend = asr_backend
        self.required_repeats = required_repeats
        self.debounce_window = debounce_window
        self.chunk_duration = chunk_duration
        self.tts_confirm = tts_confirm and (pyttsx3 is not None)
        self.sd_device = sd_device
        self.sample_rate = sample_rate
        self.fuzzy_threshold = float(fuzzy_threshold)

        self._state_lock = threading.Lock()
        self._guard_state = False

        self._callbacks_activate: List[Callable[[], None]] = []
        self._callbacks_deactivate: List[Callable[[], None]] = []

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._recent_phrases = {}  # phrase -> [timestamps]
        self._queue: "queue.Queue[str]" = queue.Queue()

        # whisper model if requested
        self._whisper_model = None
        if self.asr_backend == "whisper" and WHISPER_AVAILABLE:
            try:
                self._whisper_model = whisper.load_model("small")
                logger.info("Loaded Whisper 'small' model")
            except Exception:
                logger.exception("Failed loading whisper model")
                self._whisper_model = None

        # tts engine
        self._tts_engine = None
        if self.tts_confirm:
            try:
                self._tts_engine = pyttsx3.init()
                rate = self._tts_engine.getProperty("rate")
                self._tts_engine.setProperty("rate", max(120, rate - 20))
            except Exception:
                logger.exception("pyttsx3 init failed")
                self._tts_engine = None
                self.tts_confirm = False

        if not SD_AVAILABLE:
            logger.warning("sounddevice not available. Install: pip install SoundDevice soundfile numpy")

        # report configuration on init
        logger.debug("VoiceActivator config: repeats=%d debounce=%.1f chunk=%.1f fuzzy=%.2f asr=%s",
                     self.required_repeats, self.debounce_window, self.chunk_duration, self.fuzzy_threshold, self.asr_backend)

    # ---------------- Public API ------------------------------------------
    def start_listening(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._listen_loop, daemon=True, name="VoiceActivatorThread")
        self._thread.start()
        logger.info("VoiceActivator listening started")
        _log_event({"type": "listener_started", "asr_backend": self.asr_backend, "mode": self.status_flag})

    def stop_listening(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5.0)
        logger.info("VoiceActivator listening stopped")
        _log_event({"type": "listener_stopped", "mode": self.status_flag})

    def get_state(self) -> bool:
        with self._state_lock:
            return bool(self._guard_state)

    def set_state(self, val: bool) -> None:
        with self._state_lock:
            prev = bool(self._guard_state)
            self._guard_state = bool(val)

        if prev != self._guard_state:
            ev_type = "guard_activated" if self._guard_state else "guard_deactivated"
            _log_event({"type": ev_type, "mode": self.status_flag})
            logger.info("Guard state changed -> %s", "activated" if self._guard_state else "deactivated")
            self._display_status_flag()
            # speak confirmation if enabled
            if self._tts_engine is not None and self.tts_confirm:
                if self._guard_state:
                    self._speak("Guarding started.")
                else:
                    self._speak("Guarding stopped.")
            # emit callbacks so programmatic or voice-triggered set_state are identical
            if self._guard_state:
                self._emit_activate()
            else:
                self._emit_deactivate()

    def on_activate(self, callback: Callable[[], None]) -> None:
        self._callbacks_activate.append(callback)

    def on_deactivate(self, callback: Callable[[], None]) -> None:
        self._callbacks_deactivate.append(callback)

    @property
    def status_flag(self) -> str:
        return "guard" if self.get_state() else "idle"

    # ---------------- internal helpers ------------------------------------
    def _display_status_flag(self) -> None:
        banner = "\n>>> GUARD MODE: ON  (Guarding active) >>>\n" if self.get_state() else "\n<<< GUARD MODE: OFF (Idle) <<<\n"
        try:
            print(banner)
        except Exception:
            pass
        logger.info(banner.strip())

    def _speak(self, text: str) -> None:
        if not self.tts_confirm or self._tts_engine is None:
            logger.debug("TTS disabled; would say: %s", text)
            return
        def _run():
            try:
                self._tts_engine.say(text)
                self._tts_engine.runAndWait()
            except Exception:
                logger.exception("TTS speak failed")
        threading.Thread(target=_run, daemon=True).start()

    def _emit_activate(self):
        for cb in list(self._callbacks_activate):
            try:
                cb()
            except Exception:
                logger.exception("activate callback failed")

    def _emit_deactivate(self):
        for cb in list(self._callbacks_deactivate):
            try:
                cb()
            except Exception:
                logger.exception("deactivate callback failed")

    def _record_event_recognition(self, phrase: str, backend: str):
        event = {"type": "asr_recognition", "recognized": phrase, "backend": backend, "mode": self.status_flag}
        _log_event(event)

    # Matching: substring OR fuzzy Jaccard
    def _matches_phrase_list(self, text: str, phrase_list: List[str]) -> bool:
        text = text.lower().strip()
        for p in phrase_list:
            if p in text:
                # exact substring match
                logger.debug("MATCH (substring) text='%s' phrase='%s'", text, p)
                return True
            # fuzzy check
            j = _jaccard(text, p)
            logger.debug("Jaccard(text,phrase) = %.3f for text='%s' phrase='%s'", j, text, p)
            if j >= self.fuzzy_threshold:
                logger.debug("MATCH (fuzzy) text='%s' phrase='%s' (j=%.3f >= %.3f)", text, p, j, self.fuzzy_threshold)
                return True
        return False

    def _is_activation_phrase(self, text: str) -> bool:
        return self._matches_phrase_list(text, self.activation_phrases)

    def _is_deactivation_phrase(self, text: str) -> bool:
        return self._matches_phrase_list(text, self.deactivation_phrases)

    def _apply_debounce_and_act(self, phrase: str):
        now = time.time()
        lst = self._recent_phrases.setdefault(phrase, [])
        # keep only timestamps within debounce_window
        lst[:] = [ts for ts in lst if now - ts <= self.debounce_window]
        lst.append(now)

        # verbose debug
        logger.debug("DEBOUNCE: phrase='%s' timestamps=%s (required=%d within %.2fs)",
                     phrase, ["{:.2f}".format(now - ts) for ts in lst], self.required_repeats, self.debounce_window)
        logger.debug("COMPARE lists: activation=%s , deactivation=%s", self.activation_phrases, self.deactivation_phrases)

        is_act = self._is_activation_phrase(phrase)
        is_deact = self._is_deactivation_phrase(phrase)
        logger.debug("MATCH CHECK: phrase='%s' is_activation=%s is_deactivation=%s", phrase, is_act, is_deact)

        if len(lst) >= self.required_repeats:
            if is_act:
                if not self.get_state():
                    logger.info("Activation phrase accepted: '%s'", phrase)
                    self.set_state(True)
                else:
                    logger.debug("Already in guard state; activation ignored.")
            elif is_deact:
                if self.get_state():
                    logger.info("Deactivation phrase accepted: '%s'", phrase)
                    self.set_state(False)
                else:
                    logger.debug("Already idle; deactivation ignored.")
            else:
                logger.debug("Phrase reached repeats but matched neither activation nor deactivation lists.")
            # reset timestamps for this phrase
            self._recent_phrases[phrase] = []

    # ---------------- ASR wrappers -----------------------------------------
    def _recognize_with_sr(self, frame_bytes: bytes, sample_rate: int, sample_width: int) -> Optional[str]:
        if sr is None:
            return None
        try:
            audio_data = sr.AudioData(frame_bytes, sample_rate, sample_width)
            recognizer = sr.Recognizer()
            return recognizer.recognize_google(audio_data).lower()
        except sr.UnknownValueError:
            return None
        except Exception:
            logger.exception("speech_recognition error")
            return None

    def _recognize_with_whisper(self, float32_audio: np.ndarray) -> Optional[str]:
        if not WHISPER_AVAILABLE or self._whisper_model is None:
            return None
        try:
            result = self._whisper_model.transcribe(float32_audio, language="en", fp16=False)
            text = result.get("text", "").strip().lower()
            return text if text else None
        except Exception:
            logger.exception("Whisper transcription failed")
            return None

    # ---------------- Listening loop (sounddevice) --------------------------
    def _listen_loop(self):
        logger.debug("Enter listen loop (sd backend) asr=%s", self.asr_backend)
        if not SD_AVAILABLE:
            logger.error("sounddevice not available; cannot listen.")
            return

        sample_rate = self.sample_rate
        chunk = self.chunk_duration
        channels = 1

        if self.sd_device is not None:
            try:
                sd.default.device = self.sd_device
            except Exception:
                logger.exception("Failed to set sd.default.device")

        while not self._stop_event.is_set():
            try:
                frames = int(sample_rate * chunk)
                logger.debug("Recording %.2fs -> frames=%d", chunk, frames)
                recording = sd.rec(frames, samplerate=sample_rate, channels=channels, dtype="int16")
                sd.wait()
                if recording.size == 0:
                    logger.debug("No audio in chunk")
                    continue

                mono = recording[:, 0] if recording.ndim > 1 else recording
                frame_bytes = mono.tobytes()
                float32_audio = (mono.astype(np.float32) / 32768.0).astype(np.float32)

                recognized_text = None
                backend_used = None

                if self.asr_backend == "whisper":
                    txt = self._recognize_with_whisper(float32_audio)
                    if txt:
                        recognized_text = txt
                        backend_used = "whisper"
                    else:
                        recognized_text = self._recognize_with_sr(frame_bytes, sample_rate, 2)
                        backend_used = "speech_recognition" if recognized_text else None
                else:
                    recognized_text = self._recognize_with_sr(frame_bytes, sample_rate, 2)
                    backend_used = "speech_recognition" if recognized_text else None

                if recognized_text:
                    logger.info("Recognized: %s", recognized_text)
                    # always record recognition events
                    self._record_event_recognition(recognized_text, backend_used or "unknown")
                    try:
                        self._queue.put_nowait(recognized_text)
                    except queue.Full:
                        logger.debug("Phrase queue full; dropping")
                else:
                    logger.debug("No speech recognized in chunk")

            except Exception:
                logger.exception("Exception in listen loop; sleeping briefly.")
                time.sleep(0.5)

            # process queue phrases
            try:
                while not self._queue.empty():
                    phrase = self._queue.get_nowait()
                    if len(phrase.strip()) < 2:
                        continue
                    self._apply_debounce_and_act(phrase)
            except queue.Empty:
                pass

        logger.debug("Exit listen loop")

    # context manager
    def __enter__(self):
        self.start_listening()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop_listening()


# ---------------- CLI / helpers --------------------------------------------
def list_devices():
    if not SD_AVAILABLE:
        print("sounddevice not installed. Install with: pip install SoundDevice")
        return
    devices = sd.query_devices()
    for i, d in enumerate(devices):
        print(f"{i}: {d['name']} (max_input_channels={d.get('max_input_channels')})")


def _run_standalone(args):
    if args.list_devices:
        list_devices()
        return

    activator = VoiceActivator(
        activation_phrases=args.activation.split("|") if args.activation else None,
        deactivation_phrases=args.deactivation.split("|") if args.deactivation else None,
        asr_backend=args.asr,
        required_repeats=args.repeats,
        debounce_window=args.debounce,
        chunk_duration=args.chunk,
        tts_confirm=not args.no_tts,
        sd_device=args.sd_device,
        sample_rate=args.sample_rate,
        fuzzy_threshold=args.fuzzy_threshold,
    )

    def on_act():
        logger.info("Standalone activated callback")

    def on_deact():
        logger.info("Standalone deactivated callback")

    activator.on_activate(on_act)
    activator.on_deactivate(on_deact)

    try:
        activator.start_listening()
        logger.info("Standalone mode: listening for activation/deactivation phrases.")
        logger.info("Activation phrases: %s", activator.activation_phrases)
        logger.info("Deactivation phrases: %s", activator.deactivation_phrases)
        logger.info("Press Ctrl-C to exit.")
        while True:
            # periodic summary
            logger.debug("Mode: %s", activator.status_flag)
            time.sleep(0.5)
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt; stopping.")
    finally:
        activator.stop_listening()


def parse_args():
    p = argparse.ArgumentParser(description="VoiceActivator standalone runner (sounddevice fallback)")
    p.add_argument("--standalone", action="store_true", help="Run in standalone mode")
    p.add_argument("--list-devices", action="store_true", help="List sounddevice devices")
    p.add_argument("--activation", type=str, help="Activation phrases '|' separated", default=None)
    p.add_argument("--deactivation", type=str, help="Deactivation phrases '|' separated", default=None)
    p.add_argument("--asr", choices=["speech_recognition", "whisper"], default="speech_recognition")
    p.add_argument("--repeats", type=int, default=2, help="Repeats required for debounce")
    p.add_argument("--debounce", type=float, default=5.0, help="Debounce window (s)")
    p.add_argument("--chunk", type=float, default=4.0, help="Audio chunk duration (s)")
    p.add_argument("--sample-rate", type=int, default=16000, help="Audio sampling rate")
    p.add_argument("--no-tts", action="store_true", help="Disable TTS confirmations")
    p.add_argument("--sd-device", type=int, default=None, help="sounddevice input device index")
    p.add_argument("--fuzzy-threshold", type=float, default=0.5, help="Jaccard threshold for fuzzy phrase matching (0..1)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.standalone:
        _run_standalone(args)
    else:
        print("This module is intended to be imported. Use --standalone to run a demo.")
