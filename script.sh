# cd "C:\Users\av215\Downloads\EE-782\AI guard agent"

# # create a new venv using Python 3.10
# py -3.10 -m venv guard-py310

# # activate it (PowerShell)
# .\guard-py310\Scripts\Activate.ps1

# # If PowerShell blocks scripts, open cmd and use:
# # .\guard-py310\Scripts\activate.bat

# python3 -m venv guard-env
# source guard-env/bin/activate

# pip install --upgrade pip setuptools wheel
python -m pip install --upgrade pip setuptools wheel

pip install numpy opencv-python pillow matplotlib pandas scikit-learn
pip install speechrecognition pyttsx3 playsound requests
pip install pipwin        # Windows helper for installing binary packages


pipwin install pyaudio

# Install CPU PyTorch (official CPU wheels)
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision torchaudio

# face embeddings / recognition helper
pip install facenet-pytorch

# face detection that is lightweight and easy to install
pip install mediapipe



pip install openai-whisper   # optional offline ASR (requires torch)
pip install transformers langchain openai
pip install deepface        # optional (may pull TF; only if you want DeepFace)


pip install C:\path\to\dlib-19.xx.x-cp310-cp310-win_amd64.whl
pip install face_recognition

mkdir -p ai-guard/{logs,enrollments,intruders,recordings,assets}

python -c "import cv2, numpy, speech_recognition, pyttsx3; print('cv2', cv2.__version__, 'numpy OK'); import torch; print('torch', torch.__version__)"


pip install SpeechRecognition pyttsx3
pip install -U openai-whisper soundfile

# Invoke-WebRequest -Uri "<URL-of-PyAudio-wheel>" -OutFile "C:\Users\av215\Downloads\PyAudio-0.2.11-cp310-cp310-win_amd64.whl"
pip install simpleaudio
