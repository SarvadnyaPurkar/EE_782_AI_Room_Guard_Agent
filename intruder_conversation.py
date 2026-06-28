#!/usr/bin/env python3
"""
intruder_conversation.py

Single-global-intrusion logic:
 - When ANY unknown appears -> immediate "Who are you?"
 - If still present at 5s -> "Please leave"
 - If still present at 10s -> start alarm AND take snapshot (one snapshot per intrusion)
 - Keep alarm ringing until there are NO unknowns for `gone_consec_frames` frames
 - If unknown leaves BEFORE a level's threshold is reached, escalation is cancelled (no further levels)
 - When unknown comes back after being gone, full flow repeats.

Usage:
    python intruder_conversation.py --standalone --show --guard
    python intruder_conversation.py --standalone --show --guard --please-leave-delay 5 --alarm-start-delay 10

Make sure you have enrollments/ (optional). If none, all faces count as unknown.
Dependencies:
    pip install face_recognition opencv-python numpy pyttsx3 simpleaudio
(Windows may use winsound fallback; simpleaudio preferred.)
"""
import os
import time
import json
import threading
import logging
import argparse
from datetime import datetime
from typing import Dict, Optional

try:
    import cv2
    import numpy as np
    import face_recognition
except Exception as e:
    raise SystemExit("Missing dependency: install opencv-python, numpy, face_recognition. Error: " + str(e))

try:
    import pyttsx3
except Exception:
    pyttsx3 = None

# alarm playback
SIMPLEAUDIO_AVAILABLE = False
try:
    import simpleaudio as sa
    SIMPLEAUDIO_AVAILABLE = True
except Exception:
    SIMPLEAUDIO_AVAILABLE = False

if os.name == "nt":
    try:
        import winsound
    except Exception:
        winsound = None
else:
    winsound = None

ROOT = os.path.abspath(os.path.dirname(__file__))
ENROLL_DIR = os.path.join(ROOT, "enrollments")
INTRUDER_DIR = os.path.join(ROOT, "intruders")
LOG_DIR = os.path.join(ROOT, "logs")
ASSETS_DIR = os.path.join(ROOT, "assets")
os.makedirs(ENROLL_DIR, exist_ok=True)
os.makedirs(INTRUDER_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)

LOG_PATH = os.path.join(LOG_DIR, "guard.log")
EVENTS_PATH = os.path.join(LOG_DIR, "events.jsonl")

# Logging
logger = logging.getLogger("intruder")
logger.setLevel(logging.DEBUG)
fh = logging.FileHandler(LOG_PATH)
fh.setLevel(logging.DEBUG)
ch = logging.StreamHandler()
ch.setLevel(logging.INFO)
fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
fh.setFormatter(fmt)
ch.setFormatter(fmt)
if not logger.handlers:
    logger.addHandler(fh)
    logger.addHandler(ch)


def log_event(ev: dict):
    ev.setdefault("timestamp", datetime.utcnow().isoformat() + "Z")
    try:
        with open(EVENTS_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        logger.debug("Event: %s", ev)
    except Exception:
        logger.exception("Failed to write event: %s", ev)


def load_enrollments(enroll_dir: str):
    """Load enrollments saved as <name>_emb.npy (optional)."""
    people = {}
    meta_path = os.path.join(enroll_dir, "people.json")
    names = []
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
                names = list(meta.keys())
        except Exception:
            names = []
    if not names:
        for fn in os.listdir(enroll_dir):
            if fn.endswith("_emb.npy"):
                names.append(fn[:-8].replace("_", " "))
    for name in names:
        path = os.path.join(enroll_dir, f"{name.replace(' ', '_')}_emb.npy")
        if os.path.exists(path):
            try:
                embs = np.load(path)
                if embs.ndim == 1:
                    embs = embs.reshape(1, -1)
                people[name] = embs.astype(np.float32)
            except Exception:
                logger.exception("Failed to load embedding for %s from %s", name, path)
    logger.info("Loaded enrollments: %s", list(people.keys()))
    return people


# --- AlarmPlayer (non-blocking) ---
class AlarmPlayer:
    def __init__(self, alarm_path: Optional[str] = None):
        self.alarm_path = alarm_path
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        if self.alarm_path and not os.path.exists(self.alarm_path):
            logger.warning("Alarm file not found: %s", self.alarm_path)
            self.alarm_path = None

    def _play_loop_simpleaudio(self):
        try:
            wave = sa.WaveObject.from_wave_file(self.alarm_path)
        except Exception as e:
            logger.exception("simpleaudio failed to load alarm file: %s", e)
            return
        while not self._stop_event.is_set():
            try:
                play = wave.play()
                while play.is_playing() and not self._stop_event.is_set():
                    time.sleep(0.2)
            except Exception:
                logger.exception("simpleaudio playback error")
                break
            time.sleep(0.05)

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        if SIMPLEAUDIO_AVAILABLE and self.alarm_path:
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._play_loop_simpleaudio, daemon=True)
            self._thread.start()
            logger.info("Alarm started (simpleaudio).")
            return
        if winsound is not None and self.alarm_path:
            try:
                winsound.PlaySound(self.alarm_path, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP)
                logger.info("Alarm started (winsound async loop).")
                return
            except Exception:
                logger.exception("winsound failed to start alarm")
        # fallback beep thread
        self._stop_event.clear()
        def beep():
            while not self._stop_event.is_set():
                try:
                    if winsound is not None:
                        winsound.Beep(1000, 300)
                        time.sleep(0.2)
                    else:
                        time.sleep(0.5)
                except Exception:
                    time.sleep(0.5)
        self._thread = threading.Thread(target=beep, daemon=True)
        self._thread.start()
        logger.info("Alarm fallback beep started.")

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        if winsound is not None:
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                try:
                    winsound.PlaySound(None, winsound.SND_ASYNC)
                except Exception:
                    pass
        logger.info("Alarm stopped.")


# --- TTSEngine (robust version with fresh engine per message) ---
class TTSEngine:
    def __init__(self):
        self._lock = threading.Lock()
        self._stop = threading.Event()
        
        if pyttsx3 is None:
            logger.warning("pyttsx3 not available; TTS disabled.")
            self.available = False
            return
            
        # Test if pyttsx3 works at all
        try:
            test_engine = pyttsx3.init()
            test_engine.stop()
            del test_engine
            self.available = True
            logger.info("TTS engine available and ready.")
        except Exception as e:
            logger.exception("pyttsx3 test failed: %s", e)
            self.available = False

    def _speak_direct(self, text: str):
        """Create fresh engine and speak immediately"""
        try:
            # Create a fresh engine for each message to avoid threading issues
            engine = pyttsx3.init()
            
            # Configure engine
            try:
                engine.setProperty('rate', 150)  # Slower for clarity
                engine.setProperty('volume', 0.9)
                
                # Try to get a good voice
                voices = engine.getProperty('voices')
                if voices and len(voices) > 0:
                    engine.setProperty('voice', voices[0].id)
            except Exception:
                pass  # Use defaults if configuration fails
            
            logger.info("TTS speaking: '%s'", text)
            
            # Speak and wait for completion
            engine.say(text)
            engine.runAndWait()
            
            # Clean up
            engine.stop()
            del engine
            
            logger.info("TTS completed: '%s'", text)
            return True
            
        except Exception as e:
            logger.exception("TTS speaking failed for '%s': %s", text, e)
            return False

    def say(self, text: str, priority: bool = False):
        """Speak text immediately in a separate thread"""
        if not self.available:
            logger.info("TTS (disabled) would say: '%s'", text)
            return
        
        # Use a separate thread for each TTS call to avoid blocking
        def speak_thread():
            with self._lock:  # Ensure only one TTS at a time
                self._speak_direct(text)
        
        thread = threading.Thread(target=speak_thread, daemon=True)
        thread.start()
        
        logger.debug("Started TTS thread for: '%s'", text)

    def say_blocking(self, text: str):
        """Speak text and wait for completion (blocking call)"""
        if not self.available:
            logger.info("TTS (disabled) would say: '%s'", text)
            return False
        
        with self._lock:
            return self._speak_direct(text)

    def stop(self):
        """Stop TTS engine"""
        self._stop.set()
        logger.info("TTS engine stopped.")


# --- face recognition helper ---
def recognize_frame(frame_bgr, enrollments, threshold=0.45):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    boxes = face_recognition.face_locations(rgb, model="hog")
    encs = face_recognition.face_encodings(rgb, boxes)
    results = []
    for bbox, enc in zip(boxes, encs):
        best_name = "unknown"
        best_dist = float("inf")
        for name, embs in enrollments.items():
            if embs is None or embs.size == 0:
                continue
            dists = np.linalg.norm(embs - enc, axis=1)
            mn = float(np.min(dists))
            if mn < best_dist:
                best_dist = mn
                best_name = name
        recognized = best_dist <= threshold
        results.append({
            "name": best_name if recognized else "unknown",
            "distance": best_dist,
            "bbox": bbox,
        })
    return results


# -------------------- Main Global-intrusion loop ---------------------------
def standalone_loop(args):
    enrollments = load_enrollments(ENROLL_DIR)
    if not enrollments:
        logger.warning("No enrollments found; all faces will be treated as unknown.")

    tts = TTSEngine()
    alarm = AlarmPlayer(alarm_path=args.alarm if args.alarm else None)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")

    # intrusion state (global)
    intrusion_active = False
    intrusion_start = 0.0
    level1_done = False  # Track if "Who are you?" was said
    level2_done = False  # Track if "Please leave" was said
    alarm_started = False
    snapshot_taken = False

    absent_frames = 0
    present_frames = 0

    logger.info("Starting monitor. Press 'q' to quit. Guard mode: %s", "ON" if args.guard else "OFF")
    log_event({"type": "monitor_started", "guard": bool(args.guard)})

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.02)
                continue

            detections = recognize_frame(frame, enrollments, threshold=args.threshold)
            unknown_present = any(d["name"] == "unknown" for d in detections)

            # draw boxes for UI if requested
            for d in detections:
                top, right, bottom, left = d["bbox"]
                label = d["name"] if d["name"] != "unknown" else "INTRUDER"
                color = (0, 255, 0) if d["name"] != "unknown" else (0, 0, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            if args.guard and unknown_present:
                # reset absent counter
                absent_frames = 0
                present_frames += 1

                if not intrusion_active:
                    # start new intrusion flow immediately
                    intrusion_active = True
                    intrusion_start = time.monotonic()
                    level1_done = False
                    level2_done = False
                    alarm_started = False
                    snapshot_taken = False
                    
                    logger.info("Unknown detected -> starting intrusion flow")
                    log_event({"type": "intrusion_started", "reason": "unknown_detected"})
                    
                    # Level 1: immediate "Who are you?" with priority
                    tts.say("Who are you?", priority=True)
                    level1_done = True
                    
                else:
                    # already active -> compute elapsed while present
                    elapsed = time.monotonic() - intrusion_start

                    # Level 2: please leave
                    if (not level2_done) and elapsed >= args.please_leave_delay:
                        level2_done = True
                        logger.info("Level 2 triggered (please leave)")
                        log_event({"type": "escalation", "level": 2, "msg": "please_leave"})
                        tts.say("Please leave immediately!", priority=True)

                    # Level 3: alarm + snapshot at same moment
                    if (not alarm_started) and elapsed >= args.alarm_start_delay:
                        alarm_started = True
                        logger.info("Level 3 triggered (alarm + snapshot)")
                        log_event({"type": "escalation", "level": 3, "msg": "alarm_and_snapshot"})
                        tts.say("Security breach! Authorities have been notified!", priority=True)
                        
                        # start alarm
                        alarm.start()
                        
                        # take snapshot (use copy to be safe)
                        try:
                            snap = frame.copy()
                            ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
                            fname = f"intruder_snapshot_{ts}.jpg"
                            path = os.path.join(INTRUDER_DIR, fname)
                            ok = cv2.imwrite(path, snap)
                            if ok:
                                logger.info("Saved intruder snapshot: %s", path)
                                log_event({"type": "snapshot_saved", "path": path})
                            else:
                                logger.error("cv2.imwrite returned False for %s", path)
                                log_event({"type": "snapshot_failed", "path": path})
                        except Exception:
                            logger.exception("Snapshot failed")
                        snapshot_taken = True
                        
            else:
                # no unknown present in this frame
                present_frames = 0
                absent_frames += 1

                # If intrusion is active but unknown gone for enough frames -> end intrusion
                if intrusion_active and absent_frames >= args.gone_consec_frames:
                    logger.info("Unknown absent for %d frames -> ending intrusion", absent_frames)
                    log_event({"type": "intrusion_ended"})
                    
                    # stop alarm if it was started
                    if alarm_started:
                        alarm.stop()
                        
                    # clear any pending TTS
                    # tts.clear_queue()
                    
                    # reset state
                    intrusion_active = False
                    level1_done = False
                    level2_done = False
                    alarm_started = False
                    snapshot_taken = False
                    intrusion_start = 0.0

            # show UI if requested
            if args.show:
                state_label = "GUARD" if args.guard else "IDLE"
                status = ""
                if intrusion_active:
                    elapsed = time.monotonic() - intrusion_start
                    status = f" | INTRUDER DETECTED ({elapsed:.1f}s)"
                
                cv2.putText(frame, f"Mode: {state_label}{status}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.imshow("Intruder Monitor", frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("g"):
                    args.guard = not args.guard
                    logger.info("Toggled guard mode -> %s", "ON" if args.guard else "OFF")
                    log_event({"type": "guard_toggled", "guard": args.guard})
            else:
                # tiny sleep to avoid busy loop
                time.sleep(0.02)

    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        # cleanup
        if alarm_started:
            alarm.stop()
        try:
            tts.stop()
        except Exception:
            pass
        cap.release()
        if args.show:
            cv2.destroyAllWindows()
        log_event({"type": "monitor_stopped"})


# --------------------- CLI args -----------------------
def parse_args():
    p = argparse.ArgumentParser(description="Intruder escalation (single-global intrusion)")
    p.add_argument("--standalone", action="store_true", help="Run standalone monitor")
    p.add_argument("--camera", type=int, default=0, help="Camera index")
    p.add_argument("--threshold", type=float, default=0.45, help="Face match distance threshold")
    p.add_argument("--please-leave-delay", type=float, default=5.0, help="Seconds until 'Please leave'")
    p.add_argument("--alarm-start-delay", type=float, default=10.0, help="Seconds until alarm & snapshot")
    p.add_argument("--gone-consec-frames", type=int, default=3, help="Frames with no unknown to end intrusion")
    p.add_argument("--alarm", type=str, default=os.path.join(ASSETS_DIR, "alarm.wav"), help="Alarm wav path")
    p.add_argument("--show", action="store_true", help="Show video window")
    p.add_argument("--guard", action="store_true", help="Start in guard mode (else won't escalate)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.standalone:
        logger.info("Starting intruder_conversation (single-global). Simpleaudio=%s", SIMPLEAUDIO_AVAILABLE)
        standalone_loop(args)
    else:
        print("Run as: python intruder_conversation.py --standalone")