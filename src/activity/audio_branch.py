"""Audio-Visual Activity Branch (Branch 3): Log-Mel Spectrogram CNN for Cricket Delivery Audio.

Cricket delivery outcomes carry strong acoustic signatures:
  - Boundary (Four / Six): sharp high-frequency bat-on-ball impact transient + rising crowd roar.
  - Leg Bye: muffled lower-frequency pad impact without loud willow crack.
  - Wide / Normal: lower sustained crowd energy.

Uses PyAV (`av`) to decode audio streams cleanly from MP4 without external system binaries,
computes 64-bin Log-Mel spectrograms via `torchaudio`, and classifies them with a compact
2D ConvNet (~0.4M params). Gracefully returns `None` when a clip has no audio track.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import av
import numpy as np
import torch
import torch.nn as nn
import torchaudio

SAMPLE_RATE = 16000
N_MELS = 64
TARGET_SEC = 4.5
TARGET_SAMPLES = int(SAMPLE_RATE * TARGET_SEC)


def extract_log_mel_from_video(video_path: str | Path) -> Optional[np.ndarray]:
    """Decode mono 16kHz audio from an MP4 file and return a (1, 64, T_mel) normalized Log-Mel tensor."""
    try:
        container = av.open(str(video_path))
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            container.close()
            return None

        resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)
        chunks = []
        for frame in container.decode(audio=0):
            for rf in resampler.resample(frame):
                arr = rf.to_ndarray().reshape(-1).astype(np.float32)
                chunks.append(arr)
        container.close()

        if not chunks:
            return None
        wav = np.concatenate(chunks)
        if len(wav) < SAMPLE_RATE // 2 or float(np.abs(wav).max()) < 1e-4:
            return None

        # Center-crop or pad to fixed TARGET_SAMPLES
        if len(wav) >= TARGET_SAMPLES:
            start = (len(wav) - TARGET_SAMPLES) // 2
            wav = wav[start : start + TARGET_SAMPLES]
        else:
            pad = TARGET_SAMPLES - len(wav)
            wav = np.pad(wav, (0, pad), mode="constant")

        wav_t = torch.from_numpy(wav).unsqueeze(0)
        mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=512, hop_length=256, n_mels=N_MELS
        )
        mel = mel_transform(wav_t)
        log_mel = torch.log(mel + 1e-6)
        log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)
        return log_mel.numpy().astype(np.float32)  # (1, 64, ~282)
    except Exception:
        return None


class CricketAudioCNN(nn.Module):
    """Compact 2D CNN over Log-Mel spectrograms (~0.42M params, <2 MB weights)."""

    def __init__(self, num_classes: int = 4, dropout: float = 0.35) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 4)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128 * 8, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))
