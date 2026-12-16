#!/usr/bin/env python3
"""
openWakeWord model training, evaluation, and NPU-optimized ONNX exporter (train.py).
=============================================================================
1. Feature extraction pipeline:
   Uses openWakeWord official melspectrogram.onnx and embedding_model.onnx to extract
   96-dim speech embeddings from augmented positive and negative audio.
   Supports hardware acceleration via OpenVINO (CPU or Intel GPU).
2. Negative sample blending:
   Fuses synthetic hard negatives with ACAV100M 2000-hour negative audio features.
3. Neural network training:
   Trains a standard openWakeWord DNN classifier on CPU, CUDA, or Intel GPU (PyTorch XPU).
4. Intel NPU dedicated optimization export:
   - Pure static shape [1, 16, 96] -> [1, 1]
   - Pure Gemm + ReLU + Sigmoid computation graph for 100% NPU hardware acceleration
   - Eliminates dynamic shape compilation crashes and CPU fallback
"""

import argparse
import json
import logging
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import yaml

from i18n import t

# Optional onnx and inference runtimes
try:
    import onnx
except ImportError:
    onnx = None

try:
    import onnxruntime as ort
except ImportError:
    ort = None

try:
    import openvino as ov
except ImportError:
    ov = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("train_wakeword")

# Constants aligned with openWakeWord (80ms) and wyoming-wakeword
SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1280       # openWakeWord 80ms frame (16000 * 0.08)
MEL_HISTORY_FRAMES = 76    # History frames required by embedding model
EMBEDDING_DIM = 96         # Speech embedding vector dimension
DEFAULT_CONTEXT_LEN = 16   # openWakeWord context window frames (16 * 80ms = 1.28s)

# Constants aligned with microWakeWord (10ms)
MICRO_STEP_SAMPLES = 160   # microWakeWord 10ms frame step (16000 * 0.01)
MICRO_WIN_SAMPLES = 480    # microWakeWord 30ms STFT analysis window (16000 * 0.03)
MICRO_N_FFT = 512          # FFT size for 30ms window at 16kHz
MICRO_FEATURE_DIM = 40     # microWakeWord 40-bin mel-spectrogram feature dimension
MICRO_STRIDE = 3           # microWakeWord streaming step stride (3 * 10ms = 30ms per inference)
MICRO_CONTEXT_LEN = 126    # microWakeWord context window frames (126 * 10ms = 1.26s, divisible by stride=3)


# ==============================================================================
# Hardware Device Resolvers
# ==============================================================================
def resolve_torch_device(requested: str = "auto") -> torch.device:
    """
    Resolve PyTorch training device.
    Supports 'auto', 'cpu', 'cuda', and 'xpu' (Intel Arc / Core Ultra GPU via PyTorch 2.4+ / IPEX).
    """
    req = str(requested).lower().strip()
    if req == "auto":
        # 1. Check Intel GPU (PyTorch 2.4+ native XPU backend or IPEX)
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu")
        # 2. Check NVIDIA GPU (CUDA)
        if torch.cuda.is_available():
            return torch.device("cuda")
        # 3. Fallback to CPU
        return torch.device("cpu")
    elif req in ("xpu", "intel", "intel_gpu"):
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu")
        logger.warning("Intel XPU requested but torch.xpu is not available. Falling back to CPU.")
        return torch.device("cpu")
    elif req == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        logger.warning("CUDA requested but not available. Falling back to CPU.")
        return torch.device("cpu")
    else:
        return torch.device(req)


def find_wav_files(dir_path: Path) -> List[Path]:
    """Find all WAV files in directory recursively (case-insensitive for Linux)."""
    if not dir_path.exists():
        return []
    return sorted([p for p in dir_path.glob("**/*") if p.is_file() and p.suffix.lower() == ".wav"])


# ==============================================================================
# Feature Extraction Pipeline
# ==============================================================================
class FeatureExtractor:
    """Audio feature extraction pipeline using openWakeWord base ONNX models."""

    def __init__(self, models_dir: Path, requested_device: str = "auto") -> None:
        self.models_dir = models_dir
        melspec_p = models_dir / "melspectrogram.onnx"
        embedding_p = models_dir / "embedding_model.onnx"

        # Check parent models directory
        if not melspec_p.exists():
            parent_melspec = Path(__file__).resolve().parent.parent / "models" / "melspectrogram.onnx"
            if parent_melspec.exists():
                melspec_p = parent_melspec

        if not embedding_p.exists():
            parent_emb = Path(__file__).resolve().parent.parent / "models" / "embedding_model.onnx"
            if parent_emb.exists():
                embedding_p = parent_emb

        if not melspec_p.exists() or not embedding_p.exists():
            raise FileNotFoundError(
                t("train.extractor_missing", mel=melspec_p, emb=embedding_p)
            )

        req_dev = str(requested_device).upper().strip()
        self.actual_device = "CPU"

        # Prefer OpenVINO if GPU requested or available; otherwise onnxruntime or openvino
        if ov is not None and (req_dev in ("GPU", "AUTO") or ort is None):
            core = ov.Core()
            if req_dev in ("GPU", "AUTO") and "GPU" in core.available_devices:
                self.actual_device = "GPU"
            else:
                self.actual_device = "CPU"

            self.melspec_session = core.compile_model(core.read_model(str(melspec_p)), self.actual_device)
            self.emb_session = core.compile_model(core.read_model(str(embedding_p)), self.actual_device)
            self.backend = "openvino"
            emb_shape = self.emb_session.inputs[0].get_partial_shape()
        elif ort is not None:
            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 2
            self.melspec_session = ort.InferenceSession(str(melspec_p), opts, providers=["CPUExecutionProvider"])
            self.emb_session = ort.InferenceSession(str(embedding_p), opts, providers=["CPUExecutionProvider"])
            self.backend = "onnxruntime"
            self.emb_input_name = self.emb_session.get_inputs()[0].name
            emb_shape = self.emb_session.get_inputs()[0].shape
        elif ov is not None:
            core = ov.Core()
            self.melspec_session = core.compile_model(core.read_model(str(melspec_p)), "CPU")
            self.emb_session = core.compile_model(core.read_model(str(embedding_p)), "CPU")
            self.backend = "openvino"
            emb_shape = self.emb_session.inputs[0].get_partial_shape()
        else:
            raise RuntimeError("Please install onnxruntime or openvino (pip install onnxruntime openvino).")

        self.emb_shape = [1, MEL_HISTORY_FRAMES, 32, 1]
        try:
            if len(emb_shape) == 4 and (emb_shape[1] == 1 or str(emb_shape[1]) == "1"):
                self.emb_shape = [1, 1, MEL_HISTORY_FRAMES, 32]
        except Exception:
            pass

    def extract_features_from_audio(self, audio_16k: np.ndarray) -> np.ndarray:
        """
        Extract 96-dimensional embedding sequence from a 16kHz audio array.
        Pads audio with lead-in silence (19 chunks = 1.52s) so mel_history is primed
        before the utterance begins, exactly mirroring real-time streaming microphone conditions.
        """
        if len(audio_16k) == 0:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

        lead_chunks = MEL_HISTORY_FRAMES // 4  # 19 chunks = 24320 samples = 1.52s
        lead_samples = lead_chunks * CHUNK_SAMPLES
        tail_samples = 6 * CHUNK_SAMPLES      # 0.48s trailing silence

        # Align audio length to multiple of CHUNK_SAMPLES
        remainder = len(audio_16k) % CHUNK_SAMPLES
        if remainder != 0:
            audio_16k = np.pad(audio_16k, (0, CHUNK_SAMPLES - remainder), mode="constant")

        padded_audio = np.pad(audio_16k, (lead_samples, tail_samples), mode="constant")
        num_chunks = len(padded_audio) // CHUNK_SAMPLES

        mel_history = []
        embeddings = []

        for i in range(num_chunks):
            chunk = padded_audio[i * CHUNK_SAMPLES : (i + 1) * CHUNK_SAMPLES].astype(np.float32).reshape(1, CHUNK_SAMPLES)
            if self.backend == "onnxruntime":
                inp_name = self.melspec_session.get_inputs()[0].name
                raw_mel = self.melspec_session.run(None, {inp_name: chunk})[0]
            else:
                raw_mel = self.melspec_session([chunk])[0]

            scaled_mel = (raw_mel / 10.0) + 2.0
            mel_frame = scaled_mel.reshape(-1, 32)
            for f in mel_frame:
                mel_history.append(f)

            if len(mel_history) >= MEL_HISTORY_FRAMES:
                history_window = np.array(mel_history[-MEL_HISTORY_FRAMES:], dtype=np.float32).reshape(self.emb_shape)
                if self.backend == "onnxruntime":
                    emb = self.emb_session.run(None, {self.emb_input_name: history_window})[0]
                else:
                    emb = self.emb_session([history_window])[0]
                embeddings.append(emb.reshape(EMBEDDING_DIM))

        if not embeddings:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

        return np.array(embeddings, dtype=np.float32)


class MicroFeatureExtractor:
    """
    10ms-step 40-bin feature extractor for ESPHome microWakeWord.
    Uses `pymicro_features` (TFLite Micro frontend) when available for exact ESP32 parity;
    otherwise falls back to a 30ms-window / 10ms-step numpy 40-bin log-mel spectrogram.
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        win_samples: int = MICRO_WIN_SAMPLES,
        step_samples: int = MICRO_STEP_SAMPLES,
        n_fft: int = MICRO_N_FFT,
        n_mels: int = MICRO_FEATURE_DIM,
        f_min: float = 125.0,
        f_max: float = 7500.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.win_samples = win_samples
        self.step_samples = step_samples
        self.n_fft = n_fft
        self.n_mels = n_mels
        self._has_pymicro = False
        try:
            from pymicro_features import MicroFrontend  # noqa: F401
            self._has_pymicro = True
            self.backend = "pymicro_features"
            self.actual_device = "CPU (ESP32 MicroFrontend 10ms)"
        except ImportError:
            logger.warning(
                "pymicro_features not installed; using numpy 40-bin log-mel fallback. "
                "For best ESP32 microWakeWord accuracy, install: pip install pymicro-features"
            )
            self.backend = "numpy"
            self.actual_device = "CPU (10ms Mel Fallback)"
            self.window = np.hanning(win_samples).astype(np.float32)
            self.mel_fb = self._build_mel_filterbank(sample_rate, n_fft, n_mels, f_min, f_max)

    @staticmethod
    def _build_mel_filterbank(
        sample_rate: int, n_fft: int, n_mels: int, f_min: float, f_max: float
    ) -> np.ndarray:
        def hz_to_mel(hz: np.ndarray) -> np.ndarray:
            return 2595.0 * np.log10(1.0 + hz / 700.0)

        def mel_to_hz(mel: np.ndarray) -> np.ndarray:
            return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

        mel_points = np.linspace(hz_to_mel(np.array(f_min)), hz_to_mel(np.array(f_max)), n_mels + 2)
        hz_points = mel_to_hz(mel_points)
        bin_points = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

        n_freqs = n_fft // 2 + 1
        fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
        for m in range(1, n_mels + 1):
            f_left, f_center, f_right = bin_points[m - 1], bin_points[m], bin_points[m + 1]
            if f_center > f_left:
                for k in range(f_left, min(f_center, n_freqs)):
                    fb[m - 1, k] = (k - f_left) / (f_center - f_left)
            if f_right > f_center:
                for k in range(f_center, min(f_right, n_freqs)):
                    fb[m - 1, k] = (f_right - k) / (f_right - f_center)
        return fb

    def extract_features_from_audio(self, audio_16k: np.ndarray) -> np.ndarray:
        """
        Extract 40-dimensional features at 10ms (160 samples) step.
        Returns shape (num_frames, 40) as float32.
        """
        if len(audio_16k) == 0:
            return np.empty((0, self.n_mels), dtype=np.float32)

        audio = np.asarray(audio_16k, dtype=np.float32)
        # Pad with 0.5s lead-in silence and 0.2s trailing silence to match streaming context
        lead_samples = int(0.5 * self.sample_rate)
        tail_samples = int(0.2 * self.sample_rate)
        padded = np.pad(audio, (lead_samples, tail_samples), mode="constant")

        if self._has_pymicro:
            from pymicro_features import MicroFrontend

            frontend = MicroFrontend()
            pcm16 = np.clip(padded * 32768.0, -32768, 32767).astype(np.int16)
            pcm_bytes = pcm16.tobytes()
            features = []
            idx = 0
            total_bytes = len(pcm_bytes)
            while idx < total_bytes:
                output = frontend.process_samples(pcm_bytes[idx:])
                if output.samples_read == 0:
                    break
                idx += output.samples_read * 2  # int16 = 2 bytes per sample
                if output.features:
                    # microWakeWord scales uint16 micro_frontend features by 0.0390625 (1/25.6)
                    features.append(np.array(output.features, dtype=np.float32) * 0.0390625)
            if not features:
                return np.empty((0, self.n_mels), dtype=np.float32)
            return np.array(features, dtype=np.float32)

        if len(padded) < self.win_samples:
            padded = np.pad(padded, (0, self.win_samples - len(padded)), mode="constant")

        num_frames = 1 + (len(padded) - self.win_samples) // self.step_samples
        if num_frames <= 0:
            return np.empty((0, self.n_mels), dtype=np.float32)

        # Vectorized framing via stride_tricks
        strides = (padded.strides[0] * self.step_samples, padded.strides[0])
        frames = np.lib.stride_tricks.as_strided(
            padded, shape=(num_frames, self.win_samples), strides=strides
        )
        windowed = frames * self.window[None, :]
        spec = np.fft.rfft(windowed, n=self.n_fft, axis=1)
        power_spec = (np.abs(spec) ** 2).astype(np.float32)
        mel_energy = np.dot(power_spec, self.mel_fb.T)
        log_mel = np.log(np.maximum(mel_energy, 1e-6)).astype(np.float32)
        return log_mel


# ==============================================================================
# NPU-Optimized Neural Network Model (PyTorch)
# ==============================================================================
class NPUOptimizedWakeWordDNN(nn.Module):
    """
    Compact feedforward wake word classifier optimized for Intel NPU (OpenVINO VPUX).
    Topological features:
      - Pure Gemm + ReLU + Sigmoid computation graph
      - Static shape [1, 16, 96] -> [1, 1]
      - Dropout used during training, folded out during ONNX export
    """

    def __init__(self, context_length: int = 16, embedding_dim: int = 96, layer_size: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        input_dim = context_length * embedding_dim  # 16 * 96 = 1536
        self.context_length = context_length
        self.embedding_dim = embedding_dim

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(input_dim, layer_size)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)

        self.fc2 = nn.Linear(layer_size, layer_size)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)

        self.out_fc = nn.Linear(layer_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.flatten(x)
        h = self.drop1(self.relu1(self.fc1(h)))
        h = self.drop2(self.relu2(self.fc2(h)))
        out = self.sigmoid(self.out_fc(h))
        return out


class MicroStreamingWakeWordCNN(nn.Module):
    """
    Ultra-lightweight causal depthwise-separable 1D CNN for ESP32 / ESPHome microWakeWord.
    - Trained on [B, context_length, 40] (e.g. 126 * 10ms = 1.26s)
    - Exported as a stateful streaming TFLite model [1, 3, 40] -> [1, 1] (~25-40 KB INT8)
      with VAR_HANDLE state tensors, matching ESPHome micro_wake_word requirements.
    """

    DILATIONS = (1, 1, 1, 1)
    KERNEL_SIZE = 9

    def __init__(
        self,
        context_length: int = MICRO_CONTEXT_LEN,
        feature_dim: int = MICRO_FEATURE_DIM,
        channels: int = 32,
        stride: int = MICRO_STRIDE,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.context_length = context_length
        self.embedding_dim = feature_dim
        self.channels = channels
        self.stride = stride

        # Strided stem: compresses every `stride` (3 = 30ms) 10ms frames into 1 step
        self.stem = nn.Conv1d(feature_dim, channels, kernel_size=stride, stride=stride, padding=0)
        self.stem_relu = nn.ReLU()

        self.dw_blocks = nn.ModuleList()
        self.pw_blocks = nn.ModuleList()
        for d in self.DILATIONS:
            self.dw_blocks.append(
                nn.Conv1d(channels, channels, kernel_size=self.KERNEL_SIZE, dilation=d, groups=channels, padding=0)
            )
            self.pw_blocks.append(nn.Conv1d(channels, channels, kernel_size=1))

        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.out_fc = nn.Linear(channels, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F] -> [B, F, T]
        h = x.transpose(1, 2)
        h = self.stem_relu(self.stem(h))

        for dw, pw, d in zip(self.dw_blocks, self.pw_blocks, self.DILATIONS):
            left_pad = (self.KERNEL_SIZE - 1) * d
            h_pad = torch.nn.functional.pad(h, (left_pad, 0))
            h = self.relu(pw(dw(h_pad)))

        # Classify on the final causal frame (full receptive field over the wakeword window)
        last_step = self.drop(h[:, :, -1])
        return self.sigmoid(self.out_fc(last_step))


# ==============================================================================
# Dataset Loader
# ==============================================================================
class WakeWordDataset(Dataset):
    """Wake word training dataset combining positive, synthetic negative, and ACAV100M features."""

    def __init__(
        self,
        positive_features: List[np.ndarray],
        negative_features: List[np.ndarray],
        acav_mmap: Optional[np.ndarray] = None,
        context_len: int = 16,
        embedding_dim: int = 96,
        samples_per_epoch: int = 50000,
        neg_stride: int = 1,
    ) -> None:
        self.context_len = context_len
        self.embedding_dim = embedding_dim
        self.samples_per_epoch = samples_per_epoch

        self.pos_windows = []
        for feat in positive_features:
            if len(feat) >= context_len:
                self.pos_windows.append(feat[-context_len:])
                if len(feat) >= context_len + 1:
                    self.pos_windows.append(feat[-(context_len + 1) : -1])
            elif len(feat) > 0:
                pad_len = context_len - len(feat)
                padded = np.pad(feat, ((pad_len, 0), (0, 0)), mode="constant", constant_values=0.0)
                self.pos_windows.append(padded)

        self.neg_windows = []
        step = max(1, int(neg_stride))
        for feat in negative_features:
            if len(feat) >= context_len:
                for i in range(0, len(feat) - context_len + 1, step):
                    self.neg_windows.append(feat[i : i + context_len])
            elif len(feat) > 0:
                pad_len = context_len - len(feat)
                padded = np.pad(feat, ((pad_len, 0), (0, 0)), mode="constant", constant_values=0.0)
                self.neg_windows.append(padded)

        self.acav_mmap = acav_mmap
        self.has_acav = acav_mmap is not None and len(acav_mmap) > 0

        logger.info(
            t(
                "train.dataset_stats",
                pos=len(self.pos_windows),
                neg=len(self.neg_windows),
                acav=self.has_acav,
            )
        )

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _sample_acav_window(self) -> np.ndarray:
        """Sample a window guaranteed to be shape (context_len, embedding_dim) from ACAV100M mmap."""
        n_samples = len(self.acav_mmap)
        idx = random.randint(0, n_samples - 1)
        raw = self.acav_mmap[idx]

        # Case 1: 3D array (N, context_len, embedding_dim), e.g. (5625000, 16, 96)
        if self.acav_mmap.ndim == 3:
            t_len = raw.shape[0]
            if t_len == self.context_len:
                window = raw
            elif t_len > self.context_len:
                offset = random.randint(0, t_len - self.context_len)
                window = raw[offset : offset + self.context_len]
            else:
                pad_len = self.context_len - t_len
                window = np.pad(raw, ((pad_len, 0), (0, 0)), mode="constant", constant_values=0.0)

        # Case 2: 2D array (N, D)
        elif self.acav_mmap.ndim == 2:
            if self.acav_mmap.shape[1] == self.embedding_dim:
                # Continuous frames along axis 0
                max_start = max(0, n_samples - self.context_len - 1)
                start = random.randint(0, max_start)
                window = self.acav_mmap[start : start + self.context_len]
                if len(window) < self.context_len:
                    window = np.pad(window, ((self.context_len - len(window), 0), (0, 0)), mode="constant")
            elif self.acav_mmap.shape[1] == self.context_len * self.embedding_dim:
                window = raw.reshape(self.context_len, self.embedding_dim)
            else:
                window = raw.reshape(self.context_len, -1)[:, : self.embedding_dim]
        else:
            window = raw.reshape(self.context_len, self.embedding_dim)

        window = np.ascontiguousarray(window)
        if window.dtype == np.int16:
            window = window.astype(np.float32) / 32768.0
        elif window.dtype != np.float32:
            window = window.astype(np.float32)

        if window.shape != (self.context_len, self.embedding_dim):
            window = window.reshape(self.context_len, self.embedding_dim)

        return window

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() < 0.5 and len(self.pos_windows) > 0:
            window = random.choice(self.pos_windows)
            label = 1.0
        else:
            if self.has_acav and (len(self.neg_windows) == 0 or random.random() < 0.6):
                window = self._sample_acav_window()
            elif len(self.neg_windows) > 0:
                window = random.choice(self.neg_windows)
            elif self.has_acav:
                window = self._sample_acav_window()
            else:
                window = np.random.randn(self.context_len, self.embedding_dim).astype(np.float32) * 0.05
            label = 0.0

        window = np.ascontiguousarray(window)
        if window.dtype == np.int16:
            window = window.astype(np.float32) / 32768.0
        elif window.dtype != np.float32:
            window = window.astype(np.float32)

        if window.shape != (self.context_len, self.embedding_dim):
            window = window.reshape(self.context_len, self.embedding_dim)

        return torch.from_numpy(window).float(), torch.tensor([label], dtype=torch.float32)


# ==============================================================================
# Feature Extraction and Caching
# ==============================================================================
def extract_and_cache_features(
    audio_dir: Path,
    extractor: FeatureExtractor,
    cache_path: Path,
    desc: str,
    force_recompute: bool = False,
) -> List[np.ndarray]:
    """Batch extract features from all WAV files in directory and cache to disk."""
    wav_files = find_wav_files(audio_dir)

    if cache_path.exists() and not force_recompute:
        try:
            data = np.load(str(cache_path), allow_pickle=True)
            if len(data) > 0:
                if len(wav_files) == 0 or len(data) >= len(wav_files):
                    logger.info(t("train.cache_found", name=cache_path.name) + f" ({len(data)} items)")
                    return list(data)
                else:
                    logger.warning(
                        "Cache %s has %d items, but audio directory %s has %d files. Invalidating stale cache and re-extracting...",
                        cache_path.name, len(data), audio_dir.name, len(wav_files)
                    )
            else:
                logger.warning(
                    "Cache %s exists but is empty (0 items). Invalidation triggered for %s...",
                    cache_path.name, desc
                )
        except Exception as e:
            logger.warning("Failed to read cache %s (%s). Re-extracting...", cache_path.name, e)

    if not wav_files:
        logger.warning("No WAV files found in %s for %s features.", audio_dir, desc)
        return []

    logger.info(t("train.extracting_features", desc=desc, count=len(wav_files)))

    features_list = []
    count = 0
    for w in wav_files:
        try:
            audio, _ = sf.read(str(w), dtype="float32")
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)
            feats = extractor.extract_features_from_audio(audio)
            if len(feats) > 0:
                features_list.append(feats)
                count += 1
            if count % 100 == 0:
                print(f"\r  {t('train.feature_progress', count=count, total=len(wav_files))}", end="", flush=True)
        except Exception as e:
            logger.debug(f"Error extracting {w.name}: {e}")

    print()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(cache_path), np.array(features_list, dtype=object), allow_pickle=True)
    logger.info(t("train.feature_saved", desc=desc, path=cache_path, count=len(features_list)))
    return features_list


# ==============================================================================
# Model Evaluation
# ==============================================================================
def evaluate_model(
    model: nn.Module,
    val_pos_features: List[np.ndarray],
    val_neg_mmap: Optional[np.ndarray],
    val_hard_neg_features: Optional[List[np.ndarray]] = None,
    context_len: int = 16,
    embedding_dim: int = 96,
    cutoff: float = 0.5,
    frame_sec: float = 0.08,
) -> Tuple[float, float, float]:
    """
    Evaluate:
      1. Recall on positive wake words (target: >= 95%)
      2. Hard Negative Rejection Rate on confusable words & noise (target: >= 98%)
      3. Estimated False Alarms Per Hour (FAPH) on general audio (target: <= 0.2/hr)
    """
    model.eval()
    device = next(model.parameters()).device

    # 1. Recall on positive wake word features
    pos_correct = 0
    pos_total = 0
    with torch.no_grad():
        for feat in val_pos_features:
            if len(feat) >= context_len:
                win_np = feat[-context_len:]
            elif len(feat) > 0:
                win_np = np.pad(feat, ((context_len - len(feat), 0), (0, 0)), mode="constant")
            else:
                continue

            if win_np.shape != (context_len, embedding_dim):
                win_np = win_np.reshape(context_len, embedding_dim)

            win = torch.from_numpy(np.array(win_np, dtype=np.float32, copy=True)).unsqueeze(0).to(device)
            pred = model(win).item()
            if pred >= cutoff:
                pos_correct += 1
            pos_total += 1

    recall = (pos_correct / pos_total) if pos_total > 0 else 0.0

    # 2. Hard Negative Rejection Rate on confusable words and noise
    hard_neg_correct = 0
    hard_neg_total = 0
    if val_hard_neg_features:
        with torch.no_grad():
            for feat in val_hard_neg_features:
                if len(feat) >= context_len:
                    for i in range(0, len(feat) - context_len + 1, 2):
                        win_np = feat[i : i + context_len]
                        if win_np.shape != (context_len, embedding_dim):
                            win_np = win_np.reshape(context_len, embedding_dim)
                        win = torch.from_numpy(np.array(win_np, dtype=np.float32, copy=True)).unsqueeze(0).to(device)
                        pred = model(win).item()
                        if pred < cutoff:
                            hard_neg_correct += 1
                        hard_neg_total += 1
                elif len(feat) > 0:
                    win_np = np.pad(feat, ((context_len - len(feat), 0), (0, 0)), mode="constant")
                    if win_np.shape != (context_len, embedding_dim):
                        win_np = win_np.reshape(context_len, embedding_dim)
                    win = torch.from_numpy(np.array(win_np, dtype=np.float32, copy=True)).unsqueeze(0).to(device)
                    pred = model(win).item()
                    if pred < cutoff:
                        hard_neg_correct += 1
                    hard_neg_total += 1

    hard_neg_rejection = (hard_neg_correct / hard_neg_total) if hard_neg_total > 0 else 1.0

    # 3. Estimated False Alarms Per Hour (FAPH) on validation set features
    false_positives = 0
    total_hours = 0.0

    if val_neg_mmap is not None and len(val_neg_mmap) > 0:
        if val_neg_mmap.ndim == 3:
            total_windows = len(val_neg_mmap)
            total_hours = (total_windows * frame_sec) / 3600.0
            stride = 4
            with torch.no_grad():
                for i in range(0, total_windows, stride):
                    win_np = val_neg_mmap[i]
                    if win_np.dtype == np.int16:
                        win_np = win_np.astype(np.float32) / 32768.0
                    if win_np.shape != (context_len, embedding_dim):
                        win_np = win_np.reshape(context_len, embedding_dim)
                    win = torch.from_numpy(np.array(win_np, dtype=np.float32, copy=True)).unsqueeze(0).to(device)
                    pred = model(win).item()
                    if pred >= cutoff:
                        false_positives += 1
            faph = (false_positives * stride) / total_hours if total_hours > 0 else 0.0

        elif val_neg_mmap.ndim == 2 and len(val_neg_mmap) > context_len:
            total_frames = len(val_neg_mmap)
            total_hours = (total_frames * frame_sec) / 3600.0
            stride = 4
            with torch.no_grad():
                for i in range(0, total_frames - context_len, stride):
                    win_np = val_neg_mmap[i : i + context_len]
                    if win_np.dtype == np.int16:
                        win_np = win_np.astype(np.float32) / 32768.0
                    if win_np.shape != (context_len, embedding_dim):
                        win_np = win_np.reshape(context_len, embedding_dim)
                    win = torch.from_numpy(np.array(win_np, dtype=np.float32, copy=True)).unsqueeze(0).to(device)
                    pred = model(win).item()
                    if pred >= cutoff:
                        false_positives += 1
            faph = (false_positives * stride) / total_hours if total_hours > 0 else 0.0
        else:
            faph = 0.0
    else:
        faph = 0.0

    return recall, hard_neg_rejection, faph


# ==============================================================================
# NPU ONNX Export & External Data Bundler
# ==============================================================================
def bundle_external_data_to_single_onnx(
    onnx_path: Path,
    output_path: Optional[Path] = None,
    data_path: Optional[Path] = None,
) -> bool:
    """Bundle an ONNX model that references external data (.data) into a self-contained single ONNX file."""
    if onnx is None:
        logger.error("The 'onnx' package is required to bundle external data. Please install it with: pip install onnx")
        return False

    from onnx.external_data_helper import convert_model_from_external_data, load_external_data_for_model

    onnx_path = Path(onnx_path).resolve()
    if not onnx_path.exists():
        logger.error("Input ONNX file not found: %s", onnx_path)
        return False

    out_file = Path(output_path).resolve() if output_path else onnx_path
    temp_out = out_file.with_suffix(".bundled.tmp.onnx")

    try:
        logger.info("Loading ONNX model: %s", onnx_path)
        model = onnx.load(str(onnx_path), load_external_data=False)

        has_external = False
        for init in model.graph.initializer:
            is_ext = getattr(init, "data_location", 0) == onnx.TensorProto.EXTERNAL or bool(getattr(init, "external_data", []))
            if is_ext:
                has_external = True
                for entry in init.external_data:
                    if entry.key == "location":
                        expected_file = onnx_path.parent / entry.value
                        if not expected_file.exists():
                            if data_path and Path(data_path).exists():
                                entry.value = Path(data_path).name
                            else:
                                candidates = (
                                    list(onnx_path.parent.glob("*.data"))
                                    + list(onnx_path.parent.glob("*.tmp.onnx.data"))
                                )
                                if candidates:
                                    logger.info("Auto-mapped external data file '%s' -> '%s'", entry.value, candidates[0].name)
                                    entry.value = candidates[0].name

        if not has_external:
            logger.info("Model %s is already self-contained (no external data found).", onnx_path)
            return True

        load_external_data_for_model(model, base_dir=str(onnx_path.parent))
        convert_model_from_external_data(model)
        onnx.save_model(model, str(temp_out), save_as_external_data=False)

        verified_model = onnx.load(str(temp_out), load_external_data=False)
        onnx.checker.check_model(verified_model)
        for init in verified_model.graph.initializer:
            if getattr(init, "data_location", 0) == onnx.TensorProto.EXTERNAL or bool(getattr(init, "external_data", [])):
                raise RuntimeError(f"Initializer '{init.name}' still references external data.")

        if out_file.exists():
            out_file.unlink()
        temp_out.rename(out_file)

        final_size_kb = out_file.stat().st_size / 1024
        logger.info("✅ Successfully bundled into single ONNX file: %s (%.1f KB)", out_file, final_size_kb)
        return True
    except Exception as exc:
        logger.error("Failed to bundle external data into single ONNX: %s", exc)
        if temp_out.exists():
            temp_out.unlink()
        return False


def export_npu_optimized_onnx(
    model: nn.Module,
    output_onnx_path: Path,
    context_length: int = 16,
    embedding_dim: int = 96,
    opset: int = 17,
) -> bool:
    """Export static ONNX model optimized for Intel NPU with strictly embedded weights."""
    import inspect

    model.eval()
    dummy_input = torch.zeros(1, context_length, embedding_dim, dtype=torch.float32)

    output_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    temp_onnx = output_onnx_path.with_suffix(".tmp.onnx")

    logger.info(t("train.exporting_onnx", path=output_onnx_path.name))

    try:
        export_kwargs = {
            "input_names": ["input"],
            "output_names": ["output"],
            "opset_version": opset,
            "do_constant_folding": True,
            "dynamic_axes": None,  # Strictly static for NPU driver stability
        }

        # Inspect torch.onnx.export signature across PyTorch versions
        sig = inspect.signature(torch.onnx.export)
        if "export_params" in sig.parameters:
            export_kwargs["export_params"] = True
        if "dynamo" in sig.parameters:
            # Disable dynamo in PyTorch 2.5+ to ensure TorchScript embeds all weights directly
            export_kwargs["dynamo"] = False
        if "use_external_data_format" in sig.parameters:
            export_kwargs["use_external_data_format"] = False

        try:
            torch.onnx.export(model, dummy_input, str(temp_onnx), **export_kwargs)
        except TypeError:
            torch.onnx.export(
                model,
                dummy_input,
                str(temp_onnx),
                input_names=["input"],
                output_names=["output"],
                opset_version=opset,
                do_constant_folding=True,
                dynamic_axes=None,
            )

        # Guarantee all weights are embedded directly if onnx is available
        if onnx is not None:
            try:
                from onnx.external_data_helper import convert_model_from_external_data
                onnx_model = onnx.load(str(temp_onnx), load_external_data=True)
                convert_model_from_external_data(onnx_model)
                onnx.save_model(onnx_model, str(temp_onnx), save_as_external_data=False)
            except Exception as e:
                logger.debug("convert_model_from_external_data step skipped: %s", e)

            # Verification
            onnx_model = onnx.load(str(temp_onnx), load_external_data=False)
            onnx.checker.check_model(onnx_model)
            for init in onnx_model.graph.initializer:
                if getattr(init, "data_location", 0) == onnx.TensorProto.EXTERNAL or bool(getattr(init, "external_data", [])):
                    raise RuntimeError(
                        f"ONNX model still references external data for '{init.name}'. "
                        "All weights must be embedded into the single .onnx file."
                    )
            logger.info(t("train.onnx_verified"))

        # Clean up any external data files created during export
        for ext_f in temp_onnx.parent.glob(f"{temp_onnx.name}*.data*"):
            try:
                ext_f.unlink()
            except OSError:
                pass

        test_inp = np.random.randn(1, context_length, embedding_dim).astype(np.float32)
        with torch.no_grad():
            torch_out = model(torch.from_numpy(test_inp)).cpu().numpy()

        if ort is not None:
            sess = ort.InferenceSession(str(temp_onnx), providers=["CPUExecutionProvider"])
            ort_out = sess.run(None, {"input": test_inp})[0]
            np.testing.assert_allclose(torch_out, ort_out, rtol=1e-3, atol=1e-4)
            logger.info(t("train.onnx_numerical_match"))

        if output_onnx_path.exists():
            output_onnx_path.unlink()
        temp_onnx.rename(output_onnx_path)

        final_size_kb = output_onnx_path.stat().st_size / 1024
        if final_size_kb < 50:
            logger.warning(
                "Exported ONNX file size is unusually small (%.1f KB). "
                "Expected ~400 KB. Model weights may not be embedded correctly!",
                final_size_kb,
            )

        logger.info(t("train.export_success", path=output_onnx_path, size=final_size_kb))
        return True

    except Exception as exc:
        logger.error(t("train.export_failed", error=str(exc)))
        if temp_onnx.exists():
            temp_onnx.unlink()
        for ext_f in temp_onnx.parent.glob(f"{temp_onnx.name}*.data*"):
            try:
                ext_f.unlink()
            except OSError:
                pass
        return False


def export_tflite_model(
    model: nn.Module,
    output_tflite_path: Path,
    context_length: int = 16,
    embedding_dim: int = 96,
    quantize: bool = False,
) -> bool:
    """
    Export wake word classification model to TensorFlow Lite (.tflite) format.
    Fully compatible with microWakeWord, ESPHome, and Home Assistant.
    """
    model.eval()
    output_tflite_path = Path(output_tflite_path).resolve()
    output_tflite_path.parent.mkdir(parents=True, exist_ok=True)
    temp_tflite = output_tflite_path.with_suffix(".tmp.tflite")

    logger.info(t("train.exporting_tflite", path=output_tflite_path.name))

    # 1. Try TensorFlow / Keras backend (most common and reliable)
    try:
        import tensorflow as tf
        import os

        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
        tf.get_logger().setLevel("ERROR")

        layer_size = model.fc1.out_features

        try:
            inp = tf.keras.Input(shape=(context_length, embedding_dim), batch_size=1, name="input")
            h = tf.keras.layers.Flatten(name="flatten")(inp)
            h = tf.keras.layers.Dense(layer_size, activation="relu", name="fc1")(h)
            h = tf.keras.layers.Dense(layer_size, activation="relu", name="fc2")(h)
            out = tf.keras.layers.Dense(1, activation="sigmoid", name="out_fc")(h)
            keras_model = tf.keras.Model(inputs=inp, outputs=out)
        except Exception:
            keras_model = tf.keras.Sequential([
                tf.keras.layers.InputLayer(input_shape=(context_length, embedding_dim), batch_size=1, name="input"),
                tf.keras.layers.Flatten(name="flatten"),
                tf.keras.layers.Dense(layer_size, activation="relu", name="fc1"),
                tf.keras.layers.Dense(layer_size, activation="relu", name="fc2"),
                tf.keras.layers.Dense(1, activation="sigmoid", name="out_fc"),
            ])

        fc1_w = model.fc1.weight.detach().cpu().numpy().T
        fc1_b = model.fc1.bias.detach().cpu().numpy()
        fc2_w = model.fc2.weight.detach().cpu().numpy().T
        fc2_b = model.fc2.bias.detach().cpu().numpy()
        out_w = model.out_fc.weight.detach().cpu().numpy().T
        out_b = model.out_fc.bias.detach().cpu().numpy()

        keras_model.get_layer("fc1").set_weights([fc1_w, fc1_b])
        keras_model.get_layer("fc2").set_weights([fc2_w, fc2_b])
        keras_model.get_layer("out_fc").set_weights([out_w, out_b])

        # Verify numerical match against PyTorch
        test_inp = np.random.randn(1, context_length, embedding_dim).astype(np.float32)
        with torch.no_grad():
            py_out = model(torch.from_numpy(test_inp)).cpu().numpy()
        tf_out = keras_model(test_inp).numpy()
        np.testing.assert_allclose(py_out, tf_out, rtol=1e-3, atol=1e-4)

        converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        if quantize:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]

        tflite_bytes = converter.convert()
        with open(temp_tflite, "wb") as f:
            f.write(tflite_bytes)

        if output_tflite_path.exists():
            output_tflite_path.unlink()
        temp_tflite.rename(output_tflite_path)

        final_size_kb = output_tflite_path.stat().st_size / 1024
        logger.info(t("train.tflite_export_success", path=output_tflite_path.name, size=final_size_kb))
        return True

    except ImportError:
        pass
    except Exception as exc:
        logger.error(t("train.tflite_export_failed", error=str(exc)))
        if temp_tflite.exists():
            temp_tflite.unlink()
        return False

    # 2. Try LiteRT / ai_edge_torch backend
    try:
        try:
            import litert_torch as edge_torch
        except ImportError:
            import ai_edge_torch as edge_torch

        dummy_input = torch.zeros(1, context_length, embedding_dim, dtype=torch.float32)
        edge_model = edge_torch.convert(model, (dummy_input,))
        edge_model.export(str(temp_tflite))

        if output_tflite_path.exists():
            output_tflite_path.unlink()
        temp_tflite.rename(output_tflite_path)

        final_size_kb = output_tflite_path.stat().st_size / 1024
        logger.info(t("train.tflite_export_success", path=output_tflite_path.name, size=final_size_kb))
        return True

    except ImportError:
        pass
    except Exception as exc:
        logger.error(t("train.tflite_export_failed", error=str(exc)))
        if temp_tflite.exists():
            temp_tflite.unlink()
        return False

    # 3. No TFLite dependencies found
    logger.warning(t("train.tflite_dependency_missing"))
    return False


def export_micro_streaming_tflite(
    model: "MicroStreamingWakeWordCNN",
    output_tflite_path: Path,
    quantize: bool = True,
    representative_samples: Optional[List[np.ndarray]] = None,
) -> bool:
    """
    Export MicroStreamingWakeWordCNN to a stateful streaming TFLite model ([1, 3, 40] -> [1, 1])
    with VAR_HANDLE state tensors and full-integer INT8 input / UINT8 output quantization
    for ESP32 / ESPHome micro_wake_word.
    """
    model.eval()
    output_tflite_path = Path(output_tflite_path).resolve()
    output_tflite_path.parent.mkdir(parents=True, exist_ok=True)
    temp_tflite = output_tflite_path.with_suffix(".tmp.tflite")

    logger.info("Exporting streaming ESP32 microWakeWord TFLite model to %s ...", output_tflite_path.name)

    try:
        import tensorflow as tf

        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
        tf.get_logger().setLevel("ERROR")
    except ImportError:
        logger.warning(t("train.tflite_dependency_missing"))
        return False

    try:
        stride = model.stride
        feat_dim = model.embedding_dim
        channels = model.channels
        dilations = model.DILATIONS
        k_size = model.KERNEL_SIZE

        # Extract PyTorch weights in TF NHWC layout:
        # PyTorch Conv1d (out_c, in_c, k) -> TF Conv2d (k, 1, in_c, out_c)
        stem_w = np.transpose(model.stem.weight.detach().cpu().numpy(), (2, 0, 1))[:, None, :, :]
        stem_w = np.transpose(stem_w, (0, 1, 3, 2)).astype(np.float32)  # (stride, 1, feat_dim, channels)
        stem_b = model.stem.bias.detach().cpu().numpy().astype(np.float32)

        dw_weights, dw_biases, pw_weights, pw_biases = [], [], [], []
        for dw, pw in zip(model.dw_blocks, model.pw_blocks):
            # PyTorch DW Conv1d (channels, 1, k) -> TF DepthwiseConv2d (k, 1, channels, 1)
            dw_w = np.transpose(dw.weight.detach().cpu().numpy(), (2, 1, 0))[:, :, :, None]
            dw_w = np.transpose(dw_w, (0, 1, 2, 3)).astype(np.float32)
            # Note: shape after transpose(2,1,0) is (k, 1, channels) -> [:, :, :, None] is (k, 1, channels, 1)
            dw_weights.append(dw_w)
            dw_biases.append(dw.bias.detach().cpu().numpy().astype(np.float32))

            # PyTorch PW Conv1d (channels, channels, 1) -> TF Conv2d (1, 1, channels, channels)
            pw_w = np.transpose(pw.weight.detach().cpu().numpy(), (2, 1, 0))[None, :, :, :]
            pw_w = pw_w.reshape(1, 1, channels, channels).astype(np.float32)
            pw_weights.append(pw_w)
            pw_biases.append(pw.bias.detach().cpu().numpy().astype(np.float32))

        out_w = model.out_fc.weight.detach().cpu().numpy().T.astype(np.float32)  # (channels, 1)
        out_b = model.out_fc.bias.detach().cpu().numpy().astype(np.float32)    # (1,)

        class StreamingMicroModule(tf.Module):
            def __init__(self):
                super().__init__()
                self.stem_conv = tf.keras.layers.Conv2D(
                    filters=channels,
                    kernel_size=(stride, 1),
                    strides=(stride, 1),
                    padding="valid",
                    activation="relu",
                    use_bias=True,
                )
                self.stem_conv.build((1, stride, 1, feat_dim))
                self.stem_conv.set_weights([stem_w, stem_b])

                self.dw_convs = []
                self.pw_convs = []
                for idx, d in enumerate(dilations):
                    dw_layer = tf.keras.layers.DepthwiseConv2D(
                        kernel_size=(k_size, 1),
                        strides=(1, 1),
                        padding="valid",
                        dilation_rate=(d, 1),
                        use_bias=True,
                    )
                    dw_layer.build((1, (k_size - 1) * d + 1, 1, channels))
                    dw_layer.set_weights([dw_weights[idx], dw_biases[idx]])
                    self.dw_convs.append(dw_layer)

                    pw_layer = tf.keras.layers.Conv2D(
                        filters=channels,
                        kernel_size=(1, 1),
                        strides=(1, 1),
                        padding="valid",
                        activation="relu",
                        use_bias=True,
                    )
                    pw_layer.build((1, 1, 1, channels))
                    pw_layer.set_weights([pw_weights[idx], pw_biases[idx]])
                    self.pw_convs.append(pw_layer)

                self.head_dense = tf.keras.layers.Dense(1, activation="sigmoid", use_bias=True)
                self.head_dense.build((1, channels))
                self.head_dense.set_weights([out_w, out_b])

                self.states = [
                    tf.Variable(
                        tf.zeros([1, (k_size - 1) * d, 1, channels], dtype=tf.float32),
                        trainable=False,
                        name=f"stream_state_{idx}",
                    )
                    for idx, d in enumerate(dilations)
                ]

            @tf.function(input_signature=[tf.TensorSpec(shape=[1, stride, feat_dim], dtype=tf.float32, name="inputs")])
            def __call__(self, x):
                # x: [1, stride, feat_dim] -> [1, stride, 1, feat_dim]
                h = tf.reshape(x, [1, stride, 1, feat_dim])
                h = self.stem_conv(h)

                for idx in range(len(dilations)):
                    buf = tf.concat([self.states[idx], h], axis=1)
                    self.states[idx].assign(buf[:, 1:, :, :])
                    h = self.dw_convs[idx](buf)
                    h = self.pw_convs[idx](h)

                h_flat = tf.reshape(h, [1, channels])
                return self.head_dense(h_flat)

        tf_mod = StreamingMicroModule()

        # Verify streaming equivalence against PyTorch full-sequence forward
        ctx_len = model.context_length
        test_seq = np.random.uniform(0.0, 20.0, size=(1, ctx_len, feat_dim)).astype(np.float32)
        with torch.no_grad():
            py_out = model(torch.from_numpy(test_seq)).cpu().numpy()
        tf_out = None
        for t_idx in range(0, ctx_len - stride + 1, stride):
            chunk = tf.constant(test_seq[:, t_idx : t_idx + stride, :])
            tf_out = tf_mod(chunk).numpy()
        np.testing.assert_allclose(py_out, tf_out, rtol=1e-3, atol=1e-3)

        # Reset states before conversion
        for st in tf_mod.states:
            st.assign(tf.zeros_like(st))

        import tempfile
        with tempfile.TemporaryDirectory() as tmp_saved_dir:
            concrete_fn = tf_mod.__call__.get_concrete_function()
            tf.saved_model.save(tf_mod, tmp_saved_dir, signatures={"serving_default": concrete_fn})
            converter = tf.lite.TFLiteConverter.from_saved_model(tmp_saved_dir)
            converter.experimental_enable_resource_variables = True

            if quantize:
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                converter.inference_input_type = tf.int8
                converter.inference_output_type = tf.uint8

                def representative_dataset():
                    if representative_samples:
                        count = 0
                        for feat in representative_samples[:20]:
                            for i in range(0, len(feat) - stride + 1, stride):
                                yield [feat[i : i + stride][None, :, :].astype(np.float32)]
                                count += 1
                                if count >= 200:
                                    return
                    for _ in range(100):
                        yield [np.random.uniform(0.0, 26.0, size=(1, stride, feat_dim)).astype(np.float32)]

                converter.representative_dataset = representative_dataset
            else:
                converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]

            tflite_bytes = converter.convert()
        with open(temp_tflite, "wb") as f:
            f.write(tflite_bytes)

        if output_tflite_path.exists():
            output_tflite_path.unlink()
        temp_tflite.rename(output_tflite_path)

        # Inspect exported TFLite ops and tensor signatures for ESPHome diagnostics
        try:
            interp = tf.lite.Interpreter(model_path=str(output_tflite_path))
            inp_det = interp.get_input_details()[0]
            out_det = interp.get_output_details()[0]
            ops_used = sorted({op.get("op_name", "?") for op in interp._get_ops_details()})
            esphome_supported_ops = {
                "ASSIGN_VARIABLE", "CALL_ONCE", "CONCATENATION", "CONV_2D",
                "DEPTHWISE_CONV_2D", "FULLY_CONNECTED", "LOGISTIC", "QUANTIZE",
                "READ_VARIABLE", "RESHAPE", "SPLIT_V", "STRIDED_SLICE", "VAR_HANDLE",
            }
            unsupported = [op for op in ops_used if op not in esphome_supported_ops]
            logger.info(
                "TFLite details -> input: %s (%s, quant=%s), output: %s (%s), ops: %s",
                inp_det["shape"].tolist(),
                inp_det["dtype"].__name__,
                inp_det["quantization"],
                out_det["shape"].tolist(),
                out_det["dtype"].__name__,
                ops_used,
            )
            if unsupported:
                logger.warning("⚠️ Unsupported ops for ESPHome micro_wake_word detected: %s", unsupported)
        except Exception:
            pass

        final_size_kb = output_tflite_path.stat().st_size / 1024
        logger.info(t("train.tflite_export_success", path=output_tflite_path.name, size=final_size_kb))
        return True

    except Exception as exc:
        logger.error("Streaming microWakeWord TFLite export failed: %s", exc)
        if temp_tflite.exists():
            temp_tflite.unlink()
        return False


def save_model_artifacts(
    model: nn.Module,
    output_dir: Path,
    model_name: str,
    cfg: dict,
    context_length: int,
    embedding_dim: int,
    opset: int,
    export_onnx: bool = True,
    export_tflite: bool = True,
    quantize: bool = False,
    target: str = "openwakeword",
    frame_ms: int = 80,
    representative_samples: Optional[List[np.ndarray]] = None,
) -> Tuple[Path, Optional[Path], Optional[Path], Path]:
    """Save PyTorch weights (.pt), export static ONNX model, and export TFLite model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    final_onnx_path = output_dir / f"{model_name}.onnx"
    final_tflite_path = output_dir / f"{model_name}.tflite"
    pt_path = output_dir / f"{model_name}.pt"
    info_path = output_dir / f"{model_name}.json"

    # 1. Save PyTorch weights (.pt) for subsequent fast re-export or fine-tuning
    torch.save(model.state_dict(), str(pt_path))
    logger.info("Saved PyTorch weights: %s", pt_path)

    # 2. Export NPU static ONNX model
    onnx_ok = False
    if export_onnx:
        onnx_ok = export_npu_optimized_onnx(
            model=model,
            output_onnx_path=final_onnx_path,
            context_length=context_length,
            embedding_dim=embedding_dim,
            opset=opset,
        )

    # 3. Export microWakeWord / ESPHome compatible TFLite model
    tflite_ok = False
    tflite_int8_ok = False
    final_tflite_int8_path = output_dir / f"{model_name}_int8.tflite"
    is_streaming_micro = isinstance(model, MicroStreamingWakeWordCNN)
    if export_tflite:
        if is_streaming_micro:
            tflite_ok = export_micro_streaming_tflite(
                model=model,
                output_tflite_path=final_tflite_path,
                quantize=False,
                representative_samples=representative_samples,
            )
            if quantize:
                tflite_int8_ok = export_micro_streaming_tflite(
                    model=model,
                    output_tflite_path=final_tflite_int8_path,
                    quantize=True,
                    representative_samples=representative_samples,
                )
        else:
            tflite_ok = export_tflite_model(
                model=model,
                output_tflite_path=final_tflite_path,
                context_length=context_length,
                embedding_dim=embedding_dim,
                quantize=False,
            )
            if quantize:
                tflite_int8_ok = export_tflite_model(
                    model=model,
                    output_tflite_path=final_tflite_int8_path,
                    context_length=context_length,
                    embedding_dim=embedding_dim,
                    quantize=True,
                )

    # 4. Write model metadata JSON (and ESPHome micro_wake_word v2 manifest for microwakeword target)
    phrase = cfg.get("wakeword", {}).get("phrase") or model_name
    lang = cfg.get("wakeword", {}).get("language", "zh")
    metadata = {
        "model_name": model_name,
        "target": target,
        "window_ms": frame_ms,
        "model_type": "microWakeWord_StreamingCNN_10ms" if is_streaming_micro else "openWakeWord_DNN_NPU",
        "onnx_file": f"{model_name}.onnx" if onnx_ok else None,
        "tflite_file": f"{model_name}.tflite" if tflite_ok else None,
        "tflite_int8_file": f"{model_name}_int8.tflite" if tflite_int8_ok else None,
        "weights_file": f"{model_name}.pt",
        "phrase": phrase,
        "language": lang,
        "context_length": context_length,
        "embedding_dim": embedding_dim,
        "feature_type": "micro_frontend_40" if is_streaming_micro else "openwakeword_embedding_96",
        "recommended_cutoff": 0.55,
        "recommended_refractory": 2.0,
        "npu_compatible": target == "openwakeword",
        "input_shape": [1, model.stride, embedding_dim] if is_streaming_micro else [1, context_length, embedding_dim],
        "output_shape": [1, 1],
    }
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    esphome_manifest_path = None
    if is_streaming_micro and (tflite_int8_ok or tflite_ok):
        esphome_manifest_path = output_dir / f"{model_name}_esphome.json"
        esphome_manifest = {
            "type": "micro",
            "wake_word": phrase,
            "author": "wyoming-openvino",
            "website": "https://github.com/wyoming-openvino",
            "model": final_tflite_int8_path.name if tflite_int8_ok else final_tflite_path.name,
            "trained_languages": [lang],
            "version": 2,
            "micro": {
                "probability_cutoff": 0.55,
                "sliding_window_size": 5,
                "feature_step_size": 10,
                "tensor_arena_size": 65536,
                "minimum_esphome_version": "2024.7.0",
            },
        }
        with open(esphome_manifest_path, "w", encoding="utf-8") as f:
            json.dump(esphome_manifest, f, ensure_ascii=False, indent=2)

    print("\n======================================================================")
    print(t("train.congrats_title"))
    if onnx_ok:
        print(f"   - ONNX (Intel NPU / OpenVINO): {final_onnx_path}")
    if tflite_ok:
        print(f"   - TFLite Float32: {final_tflite_path}")
    if tflite_int8_ok:
        print(f"   - TFLite INT8 (ESP32 / ESPHome micro_wake_word): {final_tflite_int8_path}")
    if esphome_manifest_path:
        print(f"   - ESPHome Manifest JSON: {esphome_manifest_path}")
    print(f"   - PyTorch Weights: {pt_path}")
    print(f"   - Metadata: {info_path}")
    if onnx_ok:
        print(f"{t('train.wyoming_usage')}")
        print(f"   python wyoming-wakeword/wyoming-wakeword.py --model {final_onnx_path} --device NPU --cutoff 0.55")
    print("======================================================================\n")

    return pt_path, final_onnx_path if onnx_ok else None, final_tflite_path if tflite_ok else None, info_path


# ==============================================================================
# Data and Features Pre-flight Audit
# ==============================================================================
def check_and_report_training_data(data_dir: Path) -> None:
    """Audit all 8 training data components and print diagnostic report."""
    print("======================================================================")
    print("🔍 Pre-flight Training Data & Feature Diagnostic Audit")
    print(f"   Base Data Directory: {data_dir}")
    print("======================================================================")

    # 1. RIR
    rirs_dir = data_dir / "mit_rirs"
    rir_files = find_wav_files(rirs_dir)
    print(f"1. MIT RIR Impulse Responses:       {'✅' if rir_files else '⚠️'} {len(rir_files)} files in {rirs_dir}")

    # 2. Noise
    noise_dir = data_dir / "noise"
    noise_files = find_wav_files(noise_dir)
    print(f"2. Environmental Noise (ESC-50):    {'✅' if noise_files else '⚠️'} {len(noise_files)} files in {noise_dir}")

    # 3. Synthetic speech
    pos_synth = find_wav_files(data_dir / "synthetic_speech" / "positive")
    neg_synth = find_wav_files(data_dir / "synthetic_speech" / "negative")
    print(f"3. Synthetic Speech (TTS):          {'✅' if pos_synth else '❌'} Positive: {len(pos_synth)} | Negative: {len(neg_synth)}")

    # 4. Augmented speech
    pos_aug = find_wav_files(data_dir / "augmented" / "positive")
    neg_aug = find_wav_files(data_dir / "augmented" / "negative")
    print(f"4. Augmented Audio:                 {'✅' if pos_aug else '⚠️'} Positive: {len(pos_aug)} | Negative: {len(neg_aug)}")

    # 5. Feature cache
    cache_dir = data_dir / "features_cache"
    pos_cache = cache_dir / "pos_feats.npy"
    neg_cache = cache_dir / "neg_feats.npy"
    pos_c_len = len(np.load(str(pos_cache), allow_pickle=True)) if pos_cache.exists() else 0
    neg_c_len = len(np.load(str(neg_cache), allow_pickle=True)) if neg_cache.exists() else 0
    print(f"5. Features Cache:                  {'✅' if pos_c_len else '⚠️'} pos_feats: {pos_c_len} | neg_feats: {neg_c_len}")

    # 6. ACAV100M negative features
    acav_p = data_dir / "negative_features" / "openwakeword_features_ACAV100M_2000_hrs_16bit.npy"
    if acav_p.exists():
        try:
            m = np.load(str(acav_p), mmap_mode="r")
            print(f"6. ACAV100M 2000hr Negative Mmap:   ✅ {len(m):,} frames ({m.shape}, {m.dtype})")
        except Exception as e:
            print(f"6. ACAV100M Negative Mmap:          ❌ Error reading: {e}")
    else:
        print(f"6. ACAV100M Negative Mmap:          ⚠️ Not found ({acav_p.name})")

    # 7. Validation features
    val_p = data_dir / "negative_features" / "validation_set_features.npy"
    if val_p.exists():
        try:
            vm = np.load(str(val_p), mmap_mode="r")
            print(f"7. Validation Set Features:         ✅ {len(vm):,} frames ({vm.shape}, {vm.dtype})")
        except Exception as e:
            print(f"7. Validation Set Features:         ❌ Error reading: {e}")
    else:
        print(f"7. Validation Set Features:         ⚠️ Not found ({val_p.name})")

    print("======================================================================\n")


# ==============================================================================
# Main Training Function
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description=t("cli.train_help"))
    parser.add_argument("--config", default="config.yaml", help="Path to config file [default: config.yaml]")
    parser.add_argument("--steps", type=int, default=None, help="Override training steps")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--device", default=None, help="PyTorch training device (auto, cpu, cuda, xpu)")
    parser.add_argument("--feature-device", default=None, help="Feature extraction device (auto, CPU, GPU)")
    parser.add_argument(
        "--recompute-features",
        action="store_true",
        help="Force recomputing features from audio directories instead of loading from features_cache",
    )
    parser.add_argument(
        "--check-data",
        action="store_true",
        help="Perform pre-flight verification of all data directories and feature caches without training",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Skip data loading and training; directly export models (ONNX & TFLite) and metadata from existing weights (.pt)",
    )
    parser.add_argument(
        "--export-onnx",
        action="store_true",
        help="Skip data loading and training; directly export ONNX model (Intel NPU / OpenVINO) from saved weights (.pt)",
    )
    parser.add_argument(
        "--export-tflite",
        action="store_true",
        help="Skip data loading and training; directly export TFLite model (microWakeWord / ESPHome) from saved weights (.pt)",
    )
    parser.add_argument(
        "--target",
        type=str,
        choices=["openwakeword", "microwakeword"],
        default=None,
        help="Target model type & window: 'openwakeword' (80ms window, 16x96 embeddings) or 'microwakeword' (10ms window, 128x40 mel-spectrogram) [default: from config or openwakeword]",
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["all", "onnx", "tflite"],
        default="all",
        help="Export format for export mode: 'all' (both ONNX and TFLite), 'onnx', or 'tflite' [default: all]",
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Enable INT8 / dynamic range quantization for TFLite export",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to trained PyTorch weights (.pt) for export [default: output/{model_name}.pt]",
    )
    parser.add_argument(
        "--bundle-external-data",
        type=str,
        default=None,
        help="Path to an ONNX model that references external .data files to bundle into a single self-contained .onnx file",
    )
    parser.add_argument(
        "--external-data-file",
        type=str,
        default=None,
        help="Optional path to external .data file if separated from the ONNX file",
    )
    parser.add_argument(
        "--output-onnx",
        type=str,
        default=None,
        help="Optional destination path for bundled single ONNX file",
    )
    args = parser.parse_args()

    # Fast path: Bundle external data into a single self-contained ONNX file
    if args.bundle_external_data:
        success = bundle_external_data_to_single_onnx(
            onnx_path=Path(args.bundle_external_data),
            output_path=Path(args.output_onnx) if args.output_onnx else None,
            data_path=Path(args.external_data_file) if args.external_data_file else None,
        )
        sys.exit(0 if success else 1)

    cfg_path = Path(args.config).resolve()
    if not cfg_path.exists():
        cfg_path = Path(__file__).resolve().parent / "config.yaml"

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    base_dir = Path(__file__).resolve().parent
    data_dir = (base_dir / cfg["data"].get("data_dir", "./data")).resolve()
    train_cfg = cfg["training"]

    # Model name prioritization: wakeword.friend_name -> wakeword.friendly_name -> training.model_name
    model_name = (
        cfg.get("wakeword", {}).get("friend_name")
        or cfg.get("wakeword", {}).get("friendly_name")
        or train_cfg.get("model_name")
        or "my_wakeword"
    )

    target = str(args.target or train_cfg.get("target") or "openwakeword").lower().strip()
    if target not in ("openwakeword", "microwakeword"):
        raise ValueError(f"Unsupported training target '{target}'. Expected 'openwakeword' or 'microwakeword'.")

    if target == "microwakeword":
        frame_ms = 10
        frame_sec = 0.01
        raw_ctx = train_cfg.get("microwakeword_context_length", train_cfg.get("context_length"))
        context_length = MICRO_CONTEXT_LEN if (raw_ctx is None or int(raw_ctx) == DEFAULT_CONTEXT_LEN) else int(raw_ctx)
        context_length = max(MICRO_STRIDE, (context_length // MICRO_STRIDE) * MICRO_STRIDE)
        raw_dim = train_cfg.get("microwakeword_feature_dim", train_cfg.get("embedding_dim"))
        embedding_dim = MICRO_FEATURE_DIM if (raw_dim is None or int(raw_dim) == EMBEDDING_DIM) else int(raw_dim)
        artifact_name = model_name if model_name.endswith("_micro") else f"{model_name}_micro"
        cache_suffix = "_micro_10ms"
        neg_stride = 4
    else:
        frame_ms = 80
        frame_sec = 0.08
        context_length = int(train_cfg.get("context_length", DEFAULT_CONTEXT_LEN))
        embedding_dim = int(train_cfg.get("embedding_dim", EMBEDDING_DIM))
        artifact_name = model_name
        cache_suffix = ""
        neg_stride = 1

    layer_size = int(train_cfg.get("layer_size", 64))
    steps = args.steps or int(train_cfg.get("steps", 20000))
    batch_size = args.batch_size or int(train_cfg.get("batch_size", 128))
    learning_rate = args.lr or float(train_cfg.get("learning_rate", 0.001))
    dropout = float(train_cfg.get("dropout", 0.1))
    npu_cfg = train_cfg.get("npu_optimization", {})
    opset = int(npu_cfg.get("onnx_opset", 17))

    # Resolve training and feature extraction hardware devices
    train_dev_req = args.device or train_cfg.get("device", "auto")
    train_device = resolve_torch_device(train_dev_req)

    feat_dev_req = args.feature_device or train_cfg.get("feature_device", "auto")

    output_dir = (base_dir / train_cfg.get("output_dir", "./output")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    primary_output_path = output_dir / (f"{artifact_name}.tflite" if target == "microwakeword" else f"{artifact_name}.onnx")

    # Pre-flight data diagnostic check mode
    if args.check_data:
        check_and_report_training_data(data_dir)
        return

    print("======================================================================")
    print(t("train.header_title"))
    print(t("train.target_model", name=artifact_name))
    print(f"   - Target Format: {target} ({frame_ms}ms window/step, shape [1, {context_length}, {embedding_dim}])")
    print(t("train.context_window", window=context_length, sec=context_length * frame_sec))
    print(t("train.hyperparams", units=layer_size, steps=steps, batch_size=batch_size))
    print(t("train.training_device", device=str(train_device).upper()))
    print(t("train.output_path", path=primary_output_path))
    print("======================================================================")

    # --------------------------------------------------------------------------
    # Fast path: Export-only mode (skip data loading and training)
    # --------------------------------------------------------------------------
    is_export_mode = args.export_only or args.export_onnx or args.export_tflite
    if is_export_mode:
        ckpt_path = Path(args.checkpoint).resolve() if args.checkpoint else output_dir / f"{artifact_name}.pt"
        if not ckpt_path.exists():
            logger.error("Checkpoint file not found: %s. Cannot perform export without saved weights (.pt).", ckpt_path)
            sys.exit(1)

        do_onnx = (target == "openwakeword")
        do_tflite = True

        if args.export_tflite and not args.export_onnx and not args.export_only:
            do_onnx = False
            do_tflite = True
        elif args.export_onnx and not args.export_tflite and not args.export_only:
            do_onnx = True
            do_tflite = False
        elif args.format == "onnx":
            do_onnx = True
            do_tflite = False
        elif args.format == "tflite":
            do_onnx = False
            do_tflite = True

        logger.info("Loading weights from %s ...", ckpt_path)
        if target == "microwakeword":
            model = MicroStreamingWakeWordCNN(
                context_length=context_length,
                feature_dim=embedding_dim,
                channels=32,
                stride=MICRO_STRIDE,
                dropout=0.0,
            )
        else:
            model = NPUOptimizedWakeWordDNN(
                context_length=context_length,
                embedding_dim=embedding_dim,
                layer_size=layer_size,
                dropout=0.0,
            )
        state_dict = torch.load(str(ckpt_path), map_location="cpu")
        model.load_state_dict(state_dict)

        save_model_artifacts(
            model=model,
            output_dir=output_dir,
            model_name=artifact_name,
            cfg=cfg,
            context_length=context_length,
            embedding_dim=embedding_dim,
            opset=opset,
            export_onnx=do_onnx,
            export_tflite=do_tflite,
            quantize=args.quantize or (target == "microwakeword"),
            target=target,
            frame_ms=frame_ms,
        )
        return

    # 1. Initialize feature extractor
    if target == "microwakeword":
        extractor = MicroFeatureExtractor(n_mels=embedding_dim)
    else:
        models_dir = (base_dir / "lib" / "models").resolve()
        extractor = FeatureExtractor(models_dir=models_dir, requested_device=feat_dev_req)
    print(t("train.feature_device", device=f"{extractor.backend.upper()} [{extractor.actual_device}]"))

    # 2. Extract and load positive and hard negative features
    aug_pos_dir = data_dir / "augmented" / "positive"
    aug_neg_dir = data_dir / "augmented" / "negative"

    aug_pos_files = find_wav_files(aug_pos_dir)
    if not aug_pos_files:
        aug_pos_dir = data_dir / "synthetic_speech" / "positive"
        aug_pos_files = find_wav_files(aug_pos_dir)

    aug_neg_files = find_wav_files(aug_neg_dir)
    if not aug_neg_files:
        aug_neg_dir = data_dir / "synthetic_speech" / "negative"
        aug_neg_files = find_wav_files(aug_neg_dir)

    cache_dir = data_dir / "features_cache"
    pos_features = extract_and_cache_features(
        audio_dir=aug_pos_dir,
        extractor=extractor,
        cache_path=cache_dir / f"pos_feats{cache_suffix}.npy",
        desc="positive",
        force_recompute=args.recompute_features,
    )
    neg_features = extract_and_cache_features(
        audio_dir=aug_neg_dir,
        extractor=extractor,
        cache_path=cache_dir / f"neg_feats{cache_suffix}.npy",
        desc="negative",
        force_recompute=args.recompute_features,
    ) if (aug_neg_dir.exists() and len(aug_neg_files) > 0) else []

    # In microWakeWord (10ms) mode, if no hard negatives were found, fall back to ESC-50 / noise WAVs
    if target == "microwakeword" and len(neg_features) == 0:
        noise_dir = data_dir / "noise"
        if noise_dir.exists() and len(find_wav_files(noise_dir)) > 0:
            neg_features = extract_and_cache_features(
                audio_dir=noise_dir,
                extractor=extractor,
                cache_path=cache_dir / f"noise_feats{cache_suffix}.npy",
                desc="noise_negative",
                force_recompute=args.recompute_features,
            )

    # 3. Memory map ACAV100M negative features (only compatible with 80ms openWakeWord 96-dim embeddings)
    acav_path = data_dir / "negative_features" / "openwakeword_features_ACAV100M_2000_hrs_16bit.npy"
    acav_mmap = None
    if target == "openwakeword" and acav_path.exists():
        try:
            logger.info(t("train.acav_loading", name=acav_path.name))
            acav_mmap = np.load(str(acav_path), mmap_mode="r")
            logger.info(t("train.acav_mapped", count=len(acav_mmap)))
            logger.info("  -> ACAV100M array shape: %s, dtype: %s", acav_mmap.shape, acav_mmap.dtype)
        except Exception as e:
            logger.warning(t("train.acav_failed", error=str(e)))
    elif target == "microwakeword":
        logger.info("microWakeWord (10ms mel) mode: skipping 80ms 96-dim ACAV100M embedding cache; using 10ms negative audio features.")

    # 4. Load validation set features (only compatible with 80ms openWakeWord 96-dim embeddings)
    val_path = data_dir / "negative_features" / "validation_set_features.npy"
    val_mmap = None
    if target == "openwakeword" and val_path.exists():
        try:
            val_mmap = np.load(str(val_path), mmap_mode="r")
            logger.info(t("train.validation_loaded", count=len(val_mmap)))
            logger.info("  -> Validation array shape: %s, dtype: %s", val_mmap.shape, val_mmap.dtype)
        except Exception:
            pass

    # 5. Build Dataset and DataLoader
    dataset = WakeWordDataset(
        positive_features=pos_features,
        negative_features=neg_features,
        acav_mmap=acav_mmap,
        context_len=context_length,
        embedding_dim=embedding_dim,
        samples_per_epoch=steps * batch_size,
        neg_stride=neg_stride,
    )

    print("----------------------------------------------------------------------")
    print("📊 Training Dataset Distribution & Activation Verification:")
    print(f"   - Positive Audio Sources: {len(pos_features)} files -> {len(dataset.pos_windows):,} positive windows")
    print(f"   - Hard Negative Sources:  {len(neg_features)} files -> {len(dataset.neg_windows):,} negative windows")
    print(f"   - ACAV100M Negative Speech: {len(acav_mmap):,} frames (Active: {dataset.has_acav})" if dataset.has_acav else "   - ACAV100M: Not active")
    print(f"   - Validation Evaluation:    {len(val_mmap):,} frames" if val_mmap is not None else "   - Validation: Not loaded")
    print(f"   - Batch Sampling:         50% Positive, 50% Negative (60% ACAV + 40% Hard Negatives)")
    print(f"   - Loss Function Penalty:  Negative False Positive Weight = 2.5x")
    if len(dataset.neg_windows) == 0:
        logger.warning(
            "⚠️  0 hard negative windows found! If you have generated negative audio or ESC-50 noise, "
            "run with --recompute-features to invalidate stale cache."
        )
    print("----------------------------------------------------------------------")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(train_device.type in ("cuda", "xpu")),
    )

    # 6. Initialize neural network model
    if target == "microwakeword":
        model = MicroStreamingWakeWordCNN(
            context_length=context_length,
            feature_dim=embedding_dim,
            channels=32,
            stride=MICRO_STRIDE,
            dropout=dropout,
        ).to(train_device)
    else:
        model = NPUOptimizedWakeWordDNN(
            context_length=context_length,
            embedding_dim=embedding_dim,
            layer_size=layer_size,
            dropout=dropout,
        ).to(train_device)

    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)

    logger.info(t("train.start_training", steps=steps))
    start_time = time.time()
    running_loss = 0.0

    model.train()
    loader_iter = iter(loader)

    for step in range(1, steps + 1):
        try:
            x_batch, y_batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            x_batch, y_batch = next(loader_iter)

        x_batch = x_batch.to(train_device)
        y_batch = y_batch.to(train_device)

        optimizer.zero_grad()
        preds = model(x_batch)

        weights = torch.where(y_batch == 0.0, 2.5, 1.0)
        loss = torch.mean(weights * ((preds - y_batch) ** 2))
        loss.backward()
        optimizer.step()
        scheduler.step()

        running_loss += loss.item()

        if step % 200 == 0 or step == steps:
            avg_loss = running_loss / 200.0 if step % 200 == 0 else running_loss / (step % 200)
            running_loss = 0.0
            print(
                f"\r  {t('train.step_progress', step=step, steps=steps, loss=avg_loss, lr=scheduler.get_last_lr()[0])}",
                end="",
                flush=True,
            )

        if step % 2000 == 0 or step == steps:
            recall, hard_neg_rejection, faph = evaluate_model(
                model=model,
                val_pos_features=pos_features,
                val_neg_mmap=val_mmap,
                val_hard_neg_features=neg_features,
                context_len=context_length,
                embedding_dim=embedding_dim,
                cutoff=0.5,
                frame_sec=frame_sec,
            )
            print(f"\n  {t('train.val_stats', step=step, recall=recall * 100, hard_neg=hard_neg_rejection * 100, faph=faph)}")
            model.train()

    print()
    elapsed = time.time() - start_time
    logger.info(t("train.training_complete", elapsed=elapsed))

    # 7. Save weights and export target model artifacts
    export_onnx = (target == "openwakeword")
    export_tflite = True
    save_model_artifacts(
        model=model,
        output_dir=output_dir,
        model_name=artifact_name,
        cfg=cfg,
        context_length=context_length,
        embedding_dim=embedding_dim,
        opset=opset,
        export_onnx=export_onnx,
        export_tflite=export_tflite,
        quantize=args.quantize or (target == "microwakeword"),
        target=target,
        frame_ms=frame_ms,
        representative_samples=pos_features,
    )


if __name__ == "__main__":
    main()
