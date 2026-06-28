# AI Room Guard Agent

An intelligent voice-activated security system that monitors your room, detects intruders, and escalates responses automatically. Uses face recognition, motion detection, and voice commands for hands-free security management.

## Features

-  **Voice Activation** - Control the system with simple voice commands
-  **Face Recognition** - Enroll known faces and detect unknown intruders
-  **Smart Escalation** - Progressive alerts from verbal warnings to alarm
-  **Always-On Camera** - Live video feed with motion detection
-  **Auto Snapshots** - Captures intruder photos when alarm triggers
-  **Real-Time Stats** - System status and detection metrics
-  **Face Tracking** - Assigns IDs and tracks multiple faces

## Quick Start

### Installation

```bash
# Install required packages
pip install sounddevice soundfile numpy SpeechRecognition pyttsx3 simpleaudio
pip install face_recognition opencv-python
```

### Test Your Setup

```bash
# Test webcam
python test_webcam.py

# Test microphone
python test_mic_sounddevice.py
```

### Basic Usage

```bash
# Run the complete system
python main.py

# Voice commands:
# - "guard my room" or "start guarding" → Activate
# - "stop guarding" or "disarm" → Deactivate
```

## Modules

### 1. Main System (`main.py`)

The complete integrated security system with enhanced UI and real-time monitoring.

**Usage:**
```bash
python main.py [OPTIONS]
```

**Arguments:**
- `--camera INT` - Camera index (default: 0)
- `--threshold FLOAT` - Face recognition threshold (default: 0.45)
- `--please-leave-delay FLOAT` - Seconds until "Please leave" message (default: 5.0)
- `--alarm-start-delay FLOAT` - Seconds until alarm starts (default: 10.0)
- `--gone-frames INT` - Frames with no unknown to end intrusion (default: 3)
- `--no-display` - Disable video display
- `--alarm PATH` - Path to custom alarm sound file
- `--motion-sensitivity FLOAT` - Motion detection sensitivity, lower = more sensitive (default: 2500.0)

**Example:**
```bash
python main.py --camera 0 --alarm-start-delay 8 --motion-sensitivity 2000
```

### 2. Intruder Detection (`intruder_conversation.py`)

Handles escalating responses when unknown faces are detected.

**Escalation Flow:**
1. Unknown detected → "Who are you?"
2. Still present at 5s → "Please leave"
3. Still present at 10s → Alarm + snapshot
4. Alarm continues until intruder gone for 3 frames

**Standalone Usage:**
```bash
python intruder_conversation.py --standalone --show --guard
```

**Arguments:**
- `--standalone` - Run as standalone monitor
- `--camera INT` - Camera index (default: 0)
- `--threshold FLOAT` - Face match threshold (default: 0.45)
- `--please-leave-delay FLOAT` - Seconds until "Please leave" (default: 5.0)
- `--alarm-start-delay FLOAT` - Seconds until alarm starts (default: 10.0)
- `--gone-consec-frames INT` - Frames needed with no unknown to end (default: 3)
- `--alarm PATH` - Custom alarm file path
- `--show` - Show video window
- `--guard` - Start in guard mode

**Example:**
```bash
python intruder_conversation.py --standalone --show --guard --alarm-start-delay 15
```

### 3. Face Recognition (`face_recognition_module.py`)

Enroll known faces and verify identities.

**Enroll from Webcam:**
```bash
python face_recognition_module.py --mode enroll --name Aman
```

**Enroll from Images:**
```bash
python face_recognition_module.py --mode enroll --name Aman --images-dir ./images/Aman
```

**Verify Live:**
```bash
python face_recognition_module.py --mode verify
```

**Verify from Test Images:**
```bash
python face_recognition_module.py --mode verify --test-dir ./test_images
```

**Arguments:**
- `--mode {enroll,verify}` - Operation mode (required)
- `--name STR` - Name for enrollment (required for enroll mode)
- `--images-dir PATH` - Directory with images for enrollment
- `--n-images INT` - Number of images to capture from camera (default: 8)
- `--interval FLOAT` - Seconds between captures (default: 0.7)
- `--test-dir PATH` - Directory with test images for verify
- `--threshold FLOAT` - Face match threshold (default: 0.45)
- `--consecutive INT` - Frames needed to confirm identity (default: 3)

**Files Created:**
- `enrollments/people.json` - Enrolled persons metadata
- `enrollments/<name>_emb.npy` - Face embeddings (N × 128 array)

### 4. Voice Activation (`voice_activator.py`)

Voice command processing with fuzzy matching and debouncing.

**Standalone Test:**
```bash
# Quick test
python voice_activator.py --standalone --repeats 1 --no-tts

# With fuzzy matching
python voice_activator.py --standalone --fuzzy-threshold 0.5
```

**Arguments:**
- `--standalone` - Run in standalone mode
- `--list-devices` - List available audio devices
- `--activation STR` - Custom activation phrases (pipe-separated)
- `--deactivation STR` - Custom deactivation phrases (pipe-separated)
- `--asr {speech_recognition,whisper}` - Speech recognition engine (default: speech_recognition)
- `--repeats INT` - Repeats required for debounce (default: 2)
- `--debounce FLOAT` - Debounce window in seconds (default: 5.0)
- `--chunk FLOAT` - Audio chunk duration (default: 4.0)
- `--sample-rate INT` - Audio sampling rate (default: 16000)
- `--no-tts` - Disable text-to-speech confirmations
- `--sd-device INT` - Sounddevice input device index
- `--fuzzy-threshold FLOAT` - Jaccard similarity threshold for phrase matching (default: 0.5)

**Example:**
```bash
python voice_activator.py --standalone --activation "activate security|start protection" --fuzzy-threshold 0.6
```

## Default Voice Commands

**Activation:**
- "guard my room"
- "start guarding"

**Deactivation:**
- "stop guarding"
- "disarm"

## Project Structure

```
.
├── main.py                          # Main integrated system
├── intruder_conversation.py         # Intruder detection & escalation
├── face_recognition_module.py       # Face enrollment & verification
├── voice_activator.py               # Voice command processing
├── test_webcam.py                   # Webcam test utility
├── test_mic_sounddevice.py          # Microphone test utility
├── enrollments/                     # Enrolled faces database
│   ├── people.json
│   └── <name>_emb.npy
└── assets/
    └── alarm.wav                    # Default alarm sound
```

## Troubleshooting

**Camera not working?**
```bash
python test_webcam.py
```

**Microphone issues?**
```bash
python test_mic_sounddevice.py
# List available devices
python voice_activator.py --list-devices
```

**No faces detected?**
- Ensure good lighting
- Check `--threshold` value (increase if too sensitive)
- Verify enrollments exist in `enrollments/` folder

## Tips

- Lower `--threshold` = stricter face matching
- Lower `--motion-sensitivity` = more sensitive motion detection
- Adjust `--alarm-start-delay` to give more/less warning time
- Use `--fuzzy-threshold` to make voice commands more forgiving


## Credits

Built with face_recognition, OpenCV, SpeechRecognition, and pyttsx3.
