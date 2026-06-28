#!/usr/bin/env python3
"""
main.py - Enhanced Voice-Activated Security System

This integrates voice_activator.py and intruder_conversation.py into a complete system
with enhanced features including always-on camera display, motion detection, 
and face tracking.

Usage:
    python main.py

Voice commands:
    - "guard my room" / "start guarding" -> Activates guard mode
    - "stop guarding" / "disarm" -> Deactivates guard mode

Enhanced Features:
    - Always-on camera display
    - Motion detection with alerts
    - Face tracking with ID assignment
    - Real-time system statistics
    - Manual photo capture
    - Clean professional UI

Dependencies:
    pip install SoundDevice soundfile numpy SpeechRecognition pyttsx3 simpleaudio
    pip install face_recognition opencv-python
"""

import os
import sys
import time
import threading
import logging
from typing import Optional, List, Tuple
import argparse
from datetime import datetime
from collections import deque
import math

# Import our custom modules
try:
    from voice_activator import VoiceActivator
    from intruder_conversation import (
        load_enrollments, recognize_frame, TTSEngine, AlarmPlayer,
        log_event, ENROLL_DIR, INTRUDER_DIR, ASSETS_DIR
    )
except ImportError as e:
    raise SystemExit(f"Failed to import required modules: {e}")

try:
    import cv2
    import numpy as np
except ImportError as e:
    raise SystemExit(f"Missing OpenCV/numpy: {e}")

# Setup logging
logger = logging.getLogger("security_main")
logger.setLevel(logging.INFO)

class MotionDetector:
    """Simple motion detection with configurable sensitivity."""
    
    def __init__(self, sensitivity: float = 2500):
        self.sensitivity = sensitivity
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=20, varThreshold=30, detectShadows=False
        )
        self.motion_history = deque(maxlen=10)
        
    def detect_motion(self, frame: np.ndarray) -> Tuple[bool, float]:
        """Detect motion in frame. Returns (motion_detected, intensity)."""
        # Apply background subtraction
        fg_mask = self.background_subtractor.apply(frame)
        
        # Clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        
        # Calculate motion intensity
        motion_intensity = cv2.countNonZero(fg_mask)
        
        # Check if motion exceeds sensitivity threshold
        motion_detected = motion_intensity > self.sensitivity
        
        # Store in history
        self.motion_history.append(motion_intensity)
        
        return motion_detected, motion_intensity

class FaceTracker:
    """Track faces across frames with simple ID assignment."""
    
    def __init__(self, max_distance: int = 80):
        self.tracks = {}  # face_id -> (last_x, last_y, last_seen_time)
        self.next_id = 0
        self.max_distance = max_distance
        
    def update_tracks(self, detections: List[dict]):
        """Update face tracks with new detections."""
        current_time = time.monotonic()
        
        # Clean old tracks first (older than 3 seconds)
        self._cleanup_old_tracks(current_time)
        
        for detection in detections:
            bbox = detection['bbox']
            center_x = (bbox[1] + bbox[3]) // 2  # (right + left) / 2
            center_y = (bbox[0] + bbox[2]) // 2  # (top + bottom) / 2
            
            # Find closest existing track or create new one
            track_id = self._find_or_create_track(center_x, center_y, current_time)
            detection['track_id'] = track_id
    
    def _find_or_create_track(self, x: int, y: int, timestamp: float) -> int:
        """Find closest track or create new one."""
        min_distance = float('inf')
        closest_track = None
        
        for track_id, (last_x, last_y, last_time) in self.tracks.items():
            # Skip if too old (>2 seconds)
            if timestamp - last_time > 2.0:
                continue
                
            distance = math.sqrt((x - last_x)**2 + (y - last_y)**2)
            if distance < min_distance and distance < self.max_distance:
                min_distance = distance
                closest_track = track_id
        
        if closest_track is not None:
            # Update existing track
            self.tracks[closest_track] = (x, y, timestamp)
            return closest_track
        else:
            # Create new track
            track_id = self.next_id
            self.next_id += 1
            self.tracks[track_id] = (x, y, timestamp)
            return track_id
    
    def _cleanup_old_tracks(self, current_time: float):
        """Remove tracks older than 3 seconds."""
        to_remove = []
        for track_id, (_, _, last_time) in self.tracks.items():
            if current_time - last_time > 3.0:
                to_remove.append(track_id)
        
        for track_id in to_remove:
            del self.tracks[track_id]

class EnhancedSecuritySystem:
    """Enhanced security system with practical features."""
    
    def __init__(self, 
                 camera_id: int = 0,
                 face_threshold: float = 0.45,
                 please_leave_delay: float = 5.0,
                 alarm_start_delay: float = 10.0,
                 gone_consec_frames: int = 3,
                 show_video: bool = True,
                 alarm_path: Optional[str] = None):
        
        self.camera_id = camera_id
        self.face_threshold = face_threshold
        self.please_leave_delay = please_leave_delay
        self.alarm_start_delay = alarm_start_delay
        self.gone_consec_frames = gone_consec_frames
        self.show_video = show_video
        self.alarm_path = alarm_path or os.path.join(ASSETS_DIR, "alarm.wav")
        
        # System components
        self.voice_activator: Optional[VoiceActivator] = None
        self.tts: Optional[TTSEngine] = None
        self.alarm: Optional[AlarmPlayer] = None
        
        # Camera and recognition
        self.cap: Optional[cv2.VideoCapture] = None
        self.enrollments = {}
        
        # Enhanced features
        self.motion_detector = MotionDetector(sensitivity=2500)
        self.face_tracker = FaceTracker()
        
        # Performance tracking
        self.fps_counter = deque(maxlen=30)
        self.last_frame_time = time.monotonic()
        
        # System state
        self._system_running = False
        self._guard_active = False
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_monitor = threading.Event()
        
        # Intrusion state (preserved from original)
        self._intrusion_active = False
        self._intrusion_start = 0.0
        self._level1_done = False
        self._level2_done = False
        self._alarm_started = False
        self._snapshot_taken = False
        self._absent_frames = 0
        self._present_frames = 0
        
        # Motion tracking
        self._motion_alert_active = False
        self._last_motion_time = 0.0
        
    def initialize(self):
        """Initialize all system components."""
        logger.info("Initializing enhanced security system...")
        
        # Load face enrollments
        self.enrollments = load_enrollments(ENROLL_DIR)
        if not self.enrollments:
            logger.warning("No enrollments found; all faces will be treated as unknown.")
        
        # Initialize TTS
        self.tts = TTSEngine()
        
        # Initialize alarm
        self.alarm = AlarmPlayer(self.alarm_path)
        
        # Initialize voice activator
        self.voice_activator = VoiceActivator(
            activation_phrases=["guard my room", "start guarding", "activate security"],
            deactivation_phrases=["stop guarding", "disarm", "deactivate security"],
            asr_backend="speech_recognition",
            required_repeats=1,
            debounce_window=3.0,
            chunk_duration=3.0,
            tts_confirm=False,
            fuzzy_threshold=0.4
        )
        
        # Register callbacks
        self.voice_activator.on_activate(self._on_guard_activate)
        self.voice_activator.on_deactivate(self._on_guard_deactivate)
        
        # Always start camera for display
        if not self._start_camera():
            logger.warning("Failed to start camera on initialization")
        
        logger.info("Enhanced security system initialized successfully")
        log_event({"type": "enhanced_system_initialized"})
    
    def _on_guard_activate(self):
        """Callback when guard mode is activated via voice."""
        logger.info("Voice activation triggered - starting guard mode")
        self._activate_guard_mode()
    
    def _on_guard_deactivate(self):
        """Callback when guard mode is deactivated via voice."""
        logger.info("Voice deactivation triggered - stopping guard mode")
        self._deactivate_guard_mode()
    
    def _activate_guard_mode(self):
        """Activate guard mode - start monitoring."""
        if self._guard_active:
            logger.info("Guard mode already active")
            return
            
        logger.info("Activating guard mode...")
        log_event({"type": "guard_activated", "method": "voice"})
        
        # Announce activation
        if self.tts:
            self.tts.say("Guard mode activated. Monitoring for intruders.")
        
        # Ensure camera is running
        if not self.cap or not self.cap.isOpened():
            if not self._start_camera():
                logger.error("Failed to start camera - guard mode activation failed")
                if self.tts:
                    self.tts.say("Camera error. Guard mode failed to activate.")
                return
        
        # Set state
        self._guard_active = True
        
        logger.info("Enhanced guard mode activated successfully")
    
    def _deactivate_guard_mode(self):
        """Deactivate guard mode - stop monitoring but keep camera."""
        if not self._guard_active:
            logger.info("Guard mode already inactive")
            return
            
        logger.info("Deactivating guard mode...")
        log_event({"type": "guard_deactivated", "method": "voice"})
        
        # Set state
        self._guard_active = False
        
        # Stop any active alarm
        if self.alarm and self._alarm_started:
            self.alarm.stop()
        
        # Reset intrusion state
        self._reset_intrusion_state()
        
        # Announce deactivation
        if self.tts:
            self.tts.say("Guard mode deactivated. Camera display continues.")
        
        logger.info("Guard mode deactivated successfully")
    
    def _start_camera(self) -> bool:
        """Start the camera."""
        try:
            if self.cap and self.cap.isOpened():
                return True
                
            self.cap = cv2.VideoCapture(self.camera_id)
            if not self.cap.isOpened():
                logger.error(f"Could not open camera {self.camera_id}")
                return False
            
            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
                
            # Test frame capture
            ret, _ = self.cap.read()
            if not ret:
                logger.error("Camera opened but cannot read frames")
                self.cap.release()
                self.cap = None
                return False
                
            logger.info(f"Camera {self.camera_id} started successfully")
            return True
            
        except Exception as e:
            logger.exception(f"Failed to start camera: {e}")
            return False
    
    def _stop_camera(self):
        """Stop the camera."""
        try:
            if self.cap:
                self.cap.release()
                self.cap = None
            if self.show_video:
                cv2.destroyAllWindows()
            logger.info("Camera stopped")
        except Exception as e:
            logger.exception(f"Error stopping camera: {e}")
    
    def _reset_intrusion_state(self):
        """Reset all intrusion-related state."""
        self._intrusion_active = False
        self._intrusion_start = 0.0
        self._level1_done = False
        self._level2_done = False
        self._alarm_started = False
        self._snapshot_taken = False
        self._absent_frames = 0
        self._present_frames = 0
        self._motion_alert_active = False
    
    def _monitor_loop(self):
        """Enhanced monitoring loop with always-on camera display."""
        logger.info("Starting enhanced monitor loop")
        
        # Always start camera display
        if self.show_video:
            cv2.namedWindow("Enhanced Security System", cv2.WINDOW_AUTOSIZE)
        
        try:
            while self._system_running:
                if not self.cap or not self.cap.isOpened():
                    logger.warning("Camera not available in monitor loop")
                    time.sleep(1.0)
                    continue
                
                ret, frame = self.cap.read()
                if not ret:
                    logger.warning("Failed to read frame from camera")
                    time.sleep(0.1)
                    continue
                
                # Calculate FPS
                current_time = time.monotonic()
                if self.last_frame_time > 0:
                    frame_time = current_time - self.last_frame_time
                    fps = 1.0 / frame_time if frame_time > 0 else 0
                    self.fps_counter.append(fps)
                self.last_frame_time = current_time
                
                # Face recognition (always run for display)
                detections = recognize_frame(frame, self.enrollments, self.face_threshold)
                
                # Update face tracking
                self.face_tracker.update_tracks(detections)
                
                # Motion detection
                motion_detected, motion_intensity = self.motion_detector.detect_motion(frame)
                
                # Update motion alert state
                if motion_detected:
                    self._last_motion_time = current_time
                    if not self._motion_alert_active and self._guard_active:
                        self._motion_alert_active = True
                        logger.info("Motion detected")
                else:
                    # Clear motion alert after 2 seconds of no motion
                    if self._motion_alert_active and current_time - self._last_motion_time > 2.0:
                        self._motion_alert_active = False
                
                # Only run intrusion logic if guard mode is active
                if self._guard_active:
                    unknown_present = any(d["name"] == "unknown" for d in detections)
                    self._process_intrusion_logic(unknown_present, frame)
                
                # Always draw UI
                if self.show_video:
                    self._draw_enhanced_ui(frame, detections, motion_detected, motion_intensity)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        logger.info("Quit key pressed")
                        break
                    elif key == ord('p'):
                        self._take_manual_photo(frame)
                    elif key == ord('s'):
                        if self.alarm and self._alarm_started:
                            self.alarm.stop()
                            self._alarm_started = False
                            logger.info("Alarm silenced manually")
                
                # Small delay to prevent excessive CPU usage
                time.sleep(0.03)  # ~33 FPS max
                
        except Exception as e:
            logger.exception(f"Error in enhanced monitor loop: {e}")
        finally:
            logger.info("Enhanced monitor loop ended")
    
    def _take_manual_photo(self, frame: np.ndarray):
        """Take a manual photo."""
        try:
            ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            filename = f"manual_photo_{ts}.jpg"
            filepath = os.path.join(INTRUDER_DIR, filename)
            
            success = cv2.imwrite(filepath, frame.copy())
            if success:
                logger.info(f"Manual photo saved: {filepath}")
                log_event({"type": "manual_photo_saved", "path": filepath})
                if self.tts:
                    self.tts.say("Photo captured")
            else:
                logger.error(f"Failed to save manual photo: {filepath}")
        except Exception as e:
            logger.exception(f"Error taking manual photo: {e}")
    
    def _process_intrusion_logic(self, unknown_present: bool, frame: np.ndarray):
        """Process the intrusion detection logic (preserved from original)."""
        if unknown_present:
            self._absent_frames = 0
            self._present_frames += 1
            
            if not self._intrusion_active:
                # Start new intrusion
                self._intrusion_active = True
                self._intrusion_start = time.monotonic()
                self._level1_done = False
                self._level2_done = False
                self._alarm_started = False
                self._snapshot_taken = False
                
                logger.info("Unknown detected - starting intrusion sequence")
                log_event({"type": "intrusion_started", "reason": "unknown_detected"})
                
                # Level 1: Immediate "Who are you?"
                if self.tts:
                    self.tts.say("Who are you?", priority=True)
                self._level1_done = True
            
            else:
                # Continue existing intrusion
                elapsed = time.monotonic() - self._intrusion_start
                
                # Level 2: Please leave
                if not self._level2_done and elapsed >= self.please_leave_delay:
                    self._level2_done = True
                    logger.info("Level 2 triggered - please leave")
                    log_event({"type": "escalation", "level": 2, "msg": "please_leave"})
                    if self.tts:
                        self.tts.say("Please leave immediately!", priority=True)
                
                # Level 3: Alarm and snapshot
                if not self._alarm_started and elapsed >= self.alarm_start_delay:
                    self._alarm_started = True
                    logger.info("Level 3 triggered - alarm and snapshot")
                    log_event({"type": "escalation", "level": 3, "msg": "alarm_and_snapshot"})
                    
                    if self.tts:
                        self.tts.say("Security breach! Authorities have been notified!", priority=True)
                    
                    # Start alarm
                    if self.alarm:
                        self.alarm.start()
                    
                    # Take snapshot
                    self._take_snapshot(frame)
        
        else:
            # No unknown present
            self._present_frames = 0
            self._absent_frames += 1
            
            # End intrusion if absent long enough
            if self._intrusion_active and self._absent_frames >= self.gone_consec_frames:
                logger.info(f"Unknown absent for {self._absent_frames} frames - ending intrusion")
                log_event({"type": "intrusion_ended"})
                
                # Stop alarm if running
                if self._alarm_started and self.alarm:
                    self.alarm.stop()
                
                # Reset intrusion state
                self._reset_intrusion_state()
    
    def _take_snapshot(self, frame: np.ndarray):
        """Take and save a snapshot of the intruder (preserved from original)."""
        try:
            ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            filename = f"intruder_snapshot_{ts}.jpg"
            filepath = os.path.join(INTRUDER_DIR, filename)
            
            success = cv2.imwrite(filepath, frame.copy())
            if success:
                logger.info(f"Snapshot saved: {filepath}")
                log_event({"type": "snapshot_saved", "path": filepath})
            else:
                logger.error(f"Failed to save snapshot: {filepath}")
                log_event({"type": "snapshot_failed", "path": filepath})
        except Exception as e:
            logger.exception(f"Error taking snapshot: {e}")
    
    def _draw_enhanced_ui(self, frame: np.ndarray, detections: list, 
                         motion_detected: bool, motion_intensity: float):
        """Draw clean, professional UI elements."""
        try:
            height, width = frame.shape[:2]
            
            # Draw face detection boxes with tracking IDs
            for d in detections:
                top, right, bottom, left = d["bbox"]
                name = d["name"]
                track_id = d.get('track_id', '?')
                
                # Color coding
                if name == "unknown":
                    color = (0, 0, 255)  # Red for unknown
                    label = f"INTRUDER (ID: {track_id})"
                else:
                    color = (0, 255, 0)  # Green for known
                    label = f"{name} (ID: {track_id})"
                
                # Draw rectangle
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                
                # Label background
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                cv2.rectangle(frame, (left, top - 25), (left + label_size[0] + 8, top), color, -1)
                
                # Label text
                cv2.putText(frame, label, (left + 4, top - 8), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Status panel (top area)
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (width, 80), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            
            # Main status
            if self._guard_active:
                if self._intrusion_active:
                    elapsed = time.monotonic() - self._intrusion_start
                    status_text = f"SECURITY BREACH - {elapsed:.1f}s"
                    status_color = (0, 0, 255)
                else:
                    status_text = "GUARD MODE ACTIVE"
                    status_color = (0, 255, 0)
            else:
                status_text = "CAMERA DISPLAY MODE"
                status_color = (255, 255, 0)
            
            cv2.putText(frame, status_text, (10, 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            
            # Statistics line
            avg_fps = np.mean(self.fps_counter) if self.fps_counter else 0
            known_count = sum(1 for d in detections if d["name"] != "unknown")
            unknown_count = sum(1 for d in detections if d["name"] == "unknown")
            
            stats_text = f"FPS: {avg_fps:.1f} | Known: {known_count} | Unknown: {unknown_count}"
            if motion_detected:
                stats_text += f" | Motion: {motion_intensity:.0f}"
            
            cv2.putText(frame, stats_text, (10, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # Timestamp
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            time_size = cv2.getTextSize(timestamp, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
            cv2.putText(frame, timestamp, (width - time_size[0] - 10, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # Alert indicators
            alert_y = 45
            if self._alarm_started:
                cv2.putText(frame, "ALARM ACTIVE", (width - 120, alert_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
                alert_y += 20
            
            if self._motion_alert_active and self._guard_active:
                cv2.putText(frame, "MOTION DETECTED", (width - 140, alert_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            
            # Controls (bottom)
            controls_text = "Controls: [Q]uit | [P]hoto | [S]ilence | Voice: 'guard my room' / 'stop guarding'"
            cv2.putText(frame, controls_text, (10, height - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            
            cv2.imshow("Enhanced Security System", frame)
            
        except Exception as e:
            logger.exception(f"Error drawing UI: {e}")
    
    def start(self):
        """Start the enhanced security system."""
        if self._system_running:
            logger.warning("Security system already running")
            return
        
        self._system_running = True
        logger.info("Starting enhanced security system...")
        
        # Start camera immediately for always-on display
        if not self.cap or not self.cap.isOpened():
            if not self._start_camera():
                logger.error("Failed to start camera")
                self._system_running = False
                return
        
        # Start monitor loop immediately (camera display always on)
        self._stop_monitor.clear()
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            daemon=True,
            name="CameraDisplayThread"
        )
        self._monitor_thread.start()
        
        # Start voice activation
        if self.voice_activator:
            self.voice_activator.start_listening()
        
        # Initial TTS greeting
        if self.tts:
            self.tts.say("Enhanced security system ready. Camera display active. Say guard my room to activate security monitoring.")
        
        logger.info("Enhanced security system started - camera display and voice commands active")
        log_event({"type": "enhanced_system_started"})
        
        # Display instructions
        print("\n" + "="*70)
        print("ENHANCED SECURITY SYSTEM ACTIVE")
        print("="*70)
        print("Camera Display: Always On")
        print("\nVoice Commands:")
        print("  'guard my room' / 'start guarding' - Activate security monitoring")
        print("  'stop guarding' / 'disarm' - Deactivate security monitoring")
        print("\nKeyboard Controls:")
        print("  [Q] - Quit application")
        print("  [P] - Take manual photo")
        print("  [S] - Silence alarm")
        print("\nEnhanced Features:")
        print("  - Always-on camera display with clean UI")
        print("  - Motion detection with alerts")
        print("  - Face tracking with unique IDs")
        print("  - Real-time statistics (FPS, face counts)")
        print("  - Professional status indicators")
        print("\nSystem is ready! Press Ctrl+C to exit")
        print("="*70)
    
    def stop(self):
        """Stop the enhanced security system."""
        if not self._system_running:
            return
        
        logger.info("Stopping enhanced security system...")
        log_event({"type": "enhanced_system_stopping"})
        
        # Set system state
        self._system_running = False
        
        # Deactivate guard mode if active
        if self._guard_active:
            self._guard_active = False
        
        # Stop monitor thread
        self._stop_monitor.set()
        if self._monitor_thread and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=3.0)
        
        # Stop voice activator
        if self.voice_activator:
            self.voice_activator.stop_listening()
        
        # Stop alarm
        if self.alarm and self._alarm_started:
            self.alarm.stop()
        
        # Stop TTS
        if self.tts:
            self.tts.stop()
        
        # Stop camera
        self._stop_camera()
        
        logger.info("Enhanced security system stopped")
        log_event({"type": "enhanced_system_stopped"})
    
    def run(self):
        """Run the enhanced security system (blocking call)."""
        try:
            self.start()
            
            # Keep running until interrupted
            while self._system_running:
                time.sleep(1.0)
                
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        except Exception as e:
            logger.exception(f"Runtime error: {e}")
        finally:
            self.stop()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Enhanced Voice-Activated Security System")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--threshold", type=float, default=0.45, help="Face recognition threshold")
    parser.add_argument("--please-leave-delay", type=float, default=5.0, 
                       help="Seconds until 'Please leave' message")
    parser.add_argument("--alarm-start-delay", type=float, default=10.0, 
                       help="Seconds until alarm starts")
    parser.add_argument("--gone-frames", type=int, default=3, 
                       help="Frames with no unknown to end intrusion")
    parser.add_argument("--no-display", action="store_true", help="Disable video display")
    parser.add_argument("--alarm", type=str, help="Path to alarm sound file")
    parser.add_argument("--motion-sensitivity", type=float, default=2500.0,
                       help="Motion detection sensitivity (lower = more sensitive)")
    
    args = parser.parse_args()
    
    # # Create and initialize enhanced system
    # system = EnhancedSecuritySystem(
    #     camera_id=args.camera,
    #     face_threshold=args.
    
    # Create and initialize enhanced system
    system = EnhancedSecuritySystem(
        camera_id=args.camera,
        face_threshold=args.threshold,
        please_leave_delay=args.please_leave_delay,
        alarm_start_delay=args.alarm_start_delay,
        gone_consec_frames=args.gone_frames,
        show_video=not args.no_display,  # Default to show unless disabled
        alarm_path=args.alarm
    )
    
    # Set motion sensitivity if provided
    if hasattr(system, 'motion_detector'):
        system.motion_detector.sensitivity = args.motion_sensitivity
    
    try:
        system.initialize()
        system.run()
    except Exception as e:
        logger.exception(f"System error: {e}")
        print(f"\n❌ System error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()