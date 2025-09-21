import os
import subprocess
from pathlib import Path
import wave
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.conf import settings
from django.core.files.storage import default_storage
from .audio_model import predict_audio

# Path to ffmpeg executable
FFMPEG_PATH = r"C:\ffmpeg\bin\ffmpeg.exe"

def is_wav_compatible(file_path):
    """Check if WAV file is stereo, 16kHz, 16-bit PCM"""
    try:
        with wave.open(file_path, "rb") as wf:
            channels = wf.getnchannels()
            sample_rate = wf.getframerate()
            sampwidth = wf.getsampwidth()
        return channels == 2 and sample_rate == 16000 and sampwidth == 2
    except wave.Error:
        return False


@csrf_exempt
def detect_audio(request):
    if request.method == "POST":
        uploaded_file = request.FILES.get("file")
        if not uploaded_file:
            return JsonResponse({"error": "No file uploaded"}, status=400)

        # Save uploaded file
        saved_file_path = default_storage.save(uploaded_file.name, uploaded_file)
        saved_file_path = os.path.join(settings.MEDIA_ROOT, saved_file_path)

        # Determine if conversion is needed
        if is_wav_compatible(saved_file_path):
            audio_path = saved_file_path  # Use original file
        else:
            # Convert to 16kHz mono WAV
            original_path = Path(saved_file_path)
            audio_path = original_path.with_name(original_path.stem + "_converted.wav")
            cmd = [
                FFMPEG_PATH,
                "-y",
                "-i", str(original_path),
                "-ac", "2",
                "-ar", "16000",
                "-acodec", "pcm_s16le",
                str(audio_path)
            ]
            try:
                subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            except subprocess.CalledProcessError as e:
                return JsonResponse({
                    "error": "FFmpeg conversion failed",
                    "details": e.stderr.decode()
                }, status=500)

        # Run prediction
        try:
            result = predict_audio(str(audio_path))
        except Exception as e:
            return JsonResponse({"error": "Prediction failed", "details": str(e)}, status=500)

        return JsonResponse({"result": result})

    return JsonResponse({"error": "Invalid request method"}, status=405)
# After saving/converting audio
    result = predict_audio(str(audio_path))
