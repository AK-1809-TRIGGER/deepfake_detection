import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from detection.models.resnet_bigru import ResNet18BiGRU
# -------------------------------
# Define your model architecture
# -------------------------------
class AudioClassifier(nn.Module):
    def __init__(self):
        super(AudioClassifier, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 16 * 16, 128)  # ✅ adjust flatten size
        self.fc2 = nn.Linear(128, 2)  # 2 classes: Real / Fake

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)  # flatten
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# -------------------------------
# Load model + weights
# -------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # detection/
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "best_model10.pth")

model = ResNet18BiGRU(num_classes=2)   # 2 = [real, fake]
checkpoint = torch.load(MODEL_PATH, map_location="cpu")
model.load_state_dict(checkpoint, strict=False)   # strict=False avoids missing keys error
model.eval()


# -------------------------------
# Audio preprocessing
# -------------------------------
def preprocess_audio(file_path, target_sr=16000):
    waveform, sample_rate = torchaudio.load(file_path)

    # Resample to target sample rate
    if sample_rate != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=target_sr)
        waveform = resampler(waveform)

    # Convert to mono
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    # Extract log-Mel spectrogram
    mel_spec = torchaudio.transforms.MelSpectrogram(
        sample_rate=target_sr, n_mels=64
    )(waveform)

    log_mel = torch.log(mel_spec + 1e-9)

    return log_mel.unsqueeze(0).to(DEVICE)  # [1, 1, 64, T]


# -------------------------------
# Prediction function
# -------------------------------
def predict_audio(file_path):
    waveform, sample_rate = torchaudio.load(file_path)

    # Preprocessing (match training pipeline!)
    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate, n_mels=64
    )
    features = transform(waveform).unsqueeze(0)  # [1, 1, n_mels, time]

    with torch.no_grad():
        outputs = model(features)
        probs = torch.softmax(outputs, dim=1)
        pred = torch.argmax(probs, dim=1).item()

    return "Real" if pred == 0 else "Fake"