# test_mic_sounddevice.py
import sounddevice as sd
import numpy as np
import speech_recognition as sr

SAMPLE_RATE = 16000
DURATION = 4  # seconds

def record(duration=DURATION, fs=SAMPLE_RATE):
    print(f"Recording {duration}s at {fs}Hz (speak now)...")
    rec = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
    sd.wait()
    return rec

def to_audio_data(np_int16_array, sample_rate=SAMPLE_RATE):
    raw_bytes = np_int16_array.tobytes()
    sample_width = 2  # int16 => 2 bytes
    return sr.AudioData(raw_bytes, sample_rate, sample_width)

def main():
    rec = record()
    audio_data = to_audio_data(rec)
    r = sr.Recognizer()
    try:
        print("Sending to Google Speech Recognition...")
        text = r.recognize_google(audio_data)
        print("Recognized:", text)
    except sr.UnknownValueError:
        print("Google Speech could not understand audio")
    except Exception as e:
        print("ASR error:", e)

if __name__ == "__main__":
    main()
