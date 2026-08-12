#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GSI-Net with numerically stable local 2-D STFT--Gabor fusion and balanced
512-D branches.

The model supports five controlled feature configurations:

    stft:     waveform -> fixed STFT -> log power + phase unit vector -> S
    gabor:    waveform -> ordered multi-resolution complex Gabor filterbank
                         -> energy/envelope + residual phase
                         -> explicit spectro-temporal modulation maps -> G
    combined: STFT/Gabor frequency alignment -> local 2-D gated fusion
    ssl:      pre-extracted SSL sequence -> H
    full:     local 2-D acoustic fusion -> 512-D acoustic sequence
              + 512-D SSL sequence

    balanced sequence dimensions:
        A_t in R^512, H_t in R^512

    protected full-mode sequence fusion:
        Z_t = LN(H_t + r_t * Delta(A_t, H_t))

    Z -> Conformer -> frame scores q_t and attention weights alpha_t
      -> STOI_hat = sum_t alpha_t * q_t

Important design decisions
--------------------------
1. STFT and Gabor are genuinely cross-domain inputs.  The Gabor branch never
   consumes an STFT, ERB, Mel, or other spectrogram.
2. STFT is differentiably sampled onto the learnable Gabor centre-frequency
   grid.  STFT and Gabor then interact through local 3x3 convolutions and a
   time-frequency domain gate before any frequency aggregation.
3. Training uses only utterance-level STOI MSE.  No copied utterance label is
   imposed on every frame.
4. --feature_type selects stft, gabor, combined, ssl, or full.  Only ssl and
   full require --ssl_dir.  STFT+SSL and Gabor+SSL are intentionally excluded
   because they are not required by the controlled feature comparison.
5. STFT-only, Gabor-only and combined modes all expose one 512-D acoustic
   sequence to the same Conformer backend.  SSL-only exposes one 512-D SSL
   sequence.  Full mode preserves the 512-D SSL identity path and adds a
   frame-gated acoustic correction.
6. The stable-v2 implementation clamps singular low-energy derivatives, checks
   every loss and gradient update, and refuses to save invalid checkpoints.
7. This architecture is intentionally checkpoint-incompatible with the former
   frame-level hidden-fusion model and stable-v1 checkpoints; retrain it from
   random initialization.
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as AF
from scipy.stats import pearsonr, spearmanr
from torch.cuda.amp import GradScaler, autocast
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence,
    pad_sequence,
)
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


EPS = 1.0e-8
GABOR_RELIABILITY_FLOOR = 1.0e-6
MODULATION_ENERGY_FLOOR = 1.0e-4
MAX_MODULATION_RATIO = 100.0
DEFAULT_ACOUSTIC_FEATURE_DIM = 512
DEFAULT_SSL_FEATURE_DIM = 512
ARCHITECTURE_VERSION = "local2d_stft_gabor_512_stable_v2"
FEATURE_TYPES = ("stft", "gabor", "combined", "ssl", "full")
SSL_FEATURE_TYPES = {"ssl", "full"}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_list(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def parse_list_line(line: str) -> Tuple[str, float]:
    """Parse '<wav path> <STOI on 0--100 scale>' while tolerating spaces in paths."""
    try:
        wav_path, score_text = line.rsplit(maxsplit=1)
        score = float(score_text)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"Invalid list row. Expected '<wav_path> <stoi_0_to_100>', got: {line!r}"
        ) from exc
    if not math.isfinite(score):
        raise ValueError(f"Non-finite STOI label in row: {line!r}")
    return wav_path, score


def ssl_path_for_wav(wav_path: str, ssl_dir: str) -> str:
    return os.path.join(ssl_dir, Path(wav_path).stem + ".npy")


def load_ssl_array(path: str, retries: int = 5, retry_delay: float = 0.25) -> torch.Tensor:
    last_error: Optional[BaseException] = None
    array = None
    for attempt in range(max(1, retries)):
        try:
            with open(path, "rb") as handle:
                payload = handle.read()
            array = np.load(io.BytesIO(payload), allow_pickle=False)
            break
        except (OSError, EOFError, ValueError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(retry_delay * (2 ** attempt))
    if array is None:
        raise OSError(f"Failed to load SSL feature after {retries} attempts: {path}") from last_error

    array = np.asarray(array)
    if array.ndim == 1:
        array = array[None, :]
    elif array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    elif array.ndim == 3 and array.shape[1] == 1:
        array = array[:, 0, :]
    elif array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    if array.ndim != 2:
        raise ValueError(f"SSL feature must be [T,D], got {array.shape}: {path}")
    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
        raise ValueError(f"SSL feature is non-numeric or contains NaN/Inf: {path}")
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))


class STOIDataset(Dataset):
    """Loads the waveform once; both acoustic branches receive the same samples."""

    def __init__(
        self,
        rows: Sequence[str],
        ssl_dir: Optional[str],
        sample_rate: int = 16000,
        ssl_retries: int = 5,
        ssl_retry_delay: float = 0.25,
    ) -> None:
        self.rows = list(rows)
        self.ssl_dir = ssl_dir
        self.sample_rate = int(sample_rate)
        self.ssl_retries = int(ssl_retries)
        self.ssl_retry_delay = float(ssl_retry_delay)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, object]:
        wav_path, stoi_100 = parse_list_line(self.rows[index])
        # The paper/model defines STOI on a 0--100 scale.  Rare numerical
        # negatives from the STOI implementation are therefore clipped BEFORE
        # training, rather than hidden only when reporting the data distribution.
        stoi_100 = min(100.0, max(0.0, stoi_100))
        waveform, source_sr = torchaudio.load(wav_path)
        waveform = waveform.mean(dim=0)
        if source_sr != self.sample_rate:
            waveform = AF.resample(waveform, source_sr, self.sample_rate)
        waveform = waveform.float().contiguous()
        if waveform.numel() < 2:
            raise ValueError(f"Waveform is empty or too short: {wav_path}")

        ssl = None
        if self.ssl_dir is not None:
            ssl_path = ssl_path_for_wav(wav_path, self.ssl_dir)
            if not os.path.isfile(ssl_path):
                raise FileNotFoundError(f"Missing SSL feature: {ssl_path}")
            ssl = load_ssl_array(
                ssl_path,
                retries=self.ssl_retries,
                retry_delay=self.ssl_retry_delay,
            )

        return {
            "waveform": waveform,
            "wave_length": waveform.numel(),
            "ssl": ssl,
            "ssl_length": 0 if ssl is None else ssl.size(0),
            "target": torch.tensor(stoi_100 / 100.0, dtype=torch.float32),
            "path": wav_path,
        }


def collate_batch(items: Sequence[Dict[str, object]]) -> Dict[str, object]:
    waveforms = [item["waveform"] for item in items]
    wave_lengths = torch.tensor(
        [int(item["wave_length"]) for item in items], dtype=torch.long
    )
    padded_waveforms = pad_sequence(waveforms, batch_first=True)
    targets = torch.stack([item["target"] for item in items])
    paths = [str(item["path"]) for item in items]

    ssl_items = [item["ssl"] for item in items]
    if all(value is None for value in ssl_items):
        padded_ssl = None
        ssl_lengths = None
    elif any(value is None for value in ssl_items):
        raise ValueError("A batch cannot mix samples with and without SSL features.")
    else:
        ssl_dims = {int(value.size(1)) for value in ssl_items}
        if len(ssl_dims) != 1:
            raise ValueError(f"Inconsistent SSL dimensions in a batch: {sorted(ssl_dims)}")
        padded_ssl = pad_sequence(ssl_items, batch_first=True)
        ssl_lengths = torch.tensor(
            [int(item["ssl_length"]) for item in items], dtype=torch.long
        )

    return {
        "waveform": padded_waveforms,
        "wave_lengths": wave_lengths,
        "ssl": padded_ssl,
        "ssl_lengths": ssl_lengths,
        "target": targets,
        "paths": paths,
    }


def make_valid_mask(lengths: torch.Tensor, max_length: int) -> torch.Tensor:
    lengths = lengths.long().clamp(min=1, max=max_length)
    return torch.arange(max_length, device=lengths.device)[None, :] < lengths[:, None]


def sinusoidal_position_encoding(
    length: int,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return standard absolute positional encoding with shape [1,T,D]."""
    position = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    even_indices = torch.arange(0, dim, 2, device=device, dtype=torch.float32)
    angular_rate = torch.exp(-math.log(10000.0) * even_indices / max(dim, 1))
    phase = position * angular_rate[None, :]
    encoding = torch.zeros(length, dim, device=device, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(phase)
    if dim > 1:
        encoding[:, 1::2] = torch.cos(phase[:, : encoding[:, 1::2].size(1)])
    return encoding.to(dtype=dtype).unsqueeze(0)


def masked_peak_normalize(waveform: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    mask = make_valid_mask(lengths, waveform.size(1))
    masked = waveform * mask.to(waveform.dtype)
    peak = masked.abs().amax(dim=1, keepdim=True).clamp_min(EPS)
    return masked / peak


class PhaseAwareSTFT(nn.Module):
    """
    Fixed analysis:
        X[t,f] = STFT{x[n]}
        E[t,f] = log(1 + |X[t,f]|^2)
        P[t,f] = [Re(X)/|X|, Im(X)/|X|] = [cos(phi), sin(phi)]

    Using cos/sin avoids the discontinuity of a raw angle at -pi and +pi.
    """

    def __init__(self, n_fft: int = 512, hop_length: int = 256) -> None:
        super().__init__()
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.register_buffer("window", torch.hamming_window(self.n_fft), persistent=False)

    def forward(
        self, waveform: torch.Tensor, lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        waveform = masked_peak_normalize(waveform, lengths)
        spectrum = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window.to(dtype=waveform.dtype),
            center=True,
            pad_mode="constant",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        magnitude = spectrum.abs().clamp_min(EPS)
        log_power = torch.log1p(magnitude.square())
        phase_cos = spectrum.real / magnitude
        phase_sin = spectrum.imag / magnitude
        features = torch.stack([log_power, phase_cos, phase_sin], dim=1)
        features = features.permute(0, 1, 3, 2).contiguous()  # [B,3,T,F]

        frame_lengths = torch.div(
            lengths.long(), self.hop_length, rounding_mode="floor"
        ) + 1
        frame_lengths = frame_lengths.clamp(min=1, max=features.size(2))
        mask = make_valid_mask(frame_lengths, features.size(2))[:, None, :, None]
        return features * mask.to(features.dtype), frame_lengths


def hz_to_erb_rate(hz: torch.Tensor) -> torch.Tensor:
    return 21.4 * torch.log10(1.0 + 0.00437 * hz)


def erb_rate_to_hz(erb: torch.Tensor) -> torch.Tensor:
    return (torch.pow(10.0, erb / 21.4) - 1.0) / 0.00437


class OrderedMultiScaleComplexGaborAnalysis(nn.Module):
    """
    A waveform-domain, ordered, two-resolution complex Gabor analysis.

    Center frequencies are parameterized by positive ERB-rate increments, so
    they cannot cross during training:

        e_k = e_min + (e_max-e_min) cumsum(softplus(a_k)) / sum(softplus(a_k))

    The short and long filters share the ordered center frequencies but learn
    different temporal widths.  Both even kernels use padding=kernel_size//2,
    which preserves the center=True STFT frame count floor(N / hop) + 1.
    """

    def __init__(
        self,
        sample_rate: int,
        n_filters: int,
        short_kernel_size: int,
        hop_length: int,
        f_min: float,
        f_max: float,
    ) -> None:
        super().__init__()
        if n_filters < 2:
            raise ValueError("Ordered Gabor analysis requires at least two filters.")
        if short_kernel_size % 2 != 0:
            raise ValueError("Gabor kernel sizes must be even to match STFT frames.")
        self.sample_rate = int(sample_rate)
        self.n_filters = int(n_filters)
        self.hop_length = int(hop_length)
        self.f_min = float(f_min)
        self.f_max = float(f_max)
        self.kernel_sizes = (int(short_kernel_size), int(2 * short_kernel_size))

        erb_min = hz_to_erb_rate(torch.tensor(self.f_min))
        erb_max = hz_to_erb_rate(torch.tensor(self.f_max))
        initial_hz = erb_rate_to_hz(
            torch.linspace(erb_min, erb_max, self.n_filters)
        )
        # Equal positive increments initialize an ERB-spaced ordered bank.
        self.erb_increment_logits = nn.Parameter(
            torch.zeros(self.n_filters - 1)
        )

        erb_bandwidth_hz = 24.7 * (4.37 * initial_hz / 1000.0 + 1.0)
        base_sigma = 1.0 / (2.0 * math.pi * erb_bandwidth_hz)
        initial_sigma = torch.stack(
            [
                (0.75 * base_sigma).clamp(0.00035, 0.010),
                (1.60 * base_sigma).clamp(0.00050, 0.018),
            ],
            dim=0,
        )
        self.sigma_min = 0.00025
        self.sigma_max = 0.020
        sigma_ratio = (
            (initial_sigma - self.sigma_min)
            / (self.sigma_max - self.sigma_min)
        ).clamp(1.0e-4, 1.0 - 1.0e-4)
        self.sigma_logits = nn.Parameter(torch.logit(sigma_ratio))

        for scale_name, kernel_size in zip(("short", "long"), self.kernel_sizes):
            time_axis = (
                torch.arange(kernel_size, dtype=torch.float32)
                - (kernel_size - 1.0) / 2.0
            ) / float(self.sample_rate)
            self.register_buffer(
                f"time_axis_{scale_name}", time_axis, persistent=False
            )

    def center_frequencies_hz(
        self, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        increments = F.softplus(
            self.erb_increment_logits.to(device=device, dtype=dtype)
        ) + 1.0e-4
        positions = torch.cat(
            [increments.new_zeros(1), torch.cumsum(increments, dim=0)], dim=0
        )
        positions = positions / positions[-1].clamp_min(EPS)
        erb_min = positions.new_tensor(self.f_min)
        erb_max = positions.new_tensor(self.f_max)
        erb_min = hz_to_erb_rate(erb_min)
        erb_max = hz_to_erb_rate(erb_max)
        return erb_rate_to_hz(erb_min + (erb_max - erb_min) * positions)

    def _kernels(
        self,
        scale_index: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        scale_name = ("short", "long")[scale_index]
        time_axis = getattr(self, f"time_axis_{scale_name}")
        time = time_axis.to(device=device, dtype=dtype)[None, :]
        center_hz = self.center_frequencies_hz(dtype, device)
        sigma = self.sigma_min + (
            self.sigma_max - self.sigma_min
        ) * torch.sigmoid(self.sigma_logits[scale_index].to(dtype=dtype))

        envelope = torch.exp(-0.5 * (time / sigma[:, None]).square())
        phase = 2.0 * math.pi * center_hz[:, None] * time
        real = envelope * torch.cos(phase)
        imag = envelope * torch.sin(phase)

        # Weighted DC removal and joint complex unit-energy normalization.
        env_sum = envelope.sum(dim=1, keepdim=True).clamp_min(EPS)
        real = real - envelope * real.sum(dim=1, keepdim=True) / env_sum
        imag = imag - envelope * imag.sum(dim=1, keepdim=True) / env_sum
        norm = torch.sqrt(
            real.square().sum(dim=1, keepdim=True)
            + imag.square().sum(dim=1, keepdim=True)
            + EPS
        )
        return (
            (real / norm)[:, None, :],
            (imag / norm)[:, None, :],
            center_hz,
        )

    def _response(
        self,
        waveform: torch.Tensor,
        scale_index: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        real_kernel, imag_kernel, center_hz = self._kernels(
            scale_index, waveform.dtype, waveform.device
        )
        padding = self.kernel_sizes[scale_index] // 2
        real = F.conv1d(
            waveform,
            real_kernel,
            stride=self.hop_length,
            padding=padding,
        )
        imag = F.conv1d(
            waveform,
            imag_kernel,
            stride=self.hop_length,
            padding=padding,
        )
        return real, imag, center_hz

    def _residual_phase(
        self,
        real: torch.Tensor,
        imag: torch.Tensor,
        center_hz: torch.Tensor,
    ) -> torch.Tensor:
        """
        Reliability-weighted phase increment after removing carrier rotation.

        Unlike raw cos/sin phase, this emphasizes local fine-structure
        discontinuity and suppresses phase evidence in low-energy regions.
        """
        numerical_eps = max(EPS, torch.finfo(real.dtype).tiny)
        magnitude = (
            torch.sqrt(
                real.square() + imag.square() + numerical_eps
            )
            - math.sqrt(numerical_eps)
        ).clamp_min(0.0)
        cross_real = (
            real[:, :, 1:] * real[:, :, :-1]
            + imag[:, :, 1:] * imag[:, :, :-1]
        )
        cross_imag = (
            imag[:, :, 1:] * real[:, :, :-1]
            - real[:, :, 1:] * imag[:, :, :-1]
        )
        cross_norm = torch.sqrt(
            (real[:, :, 1:].square() + imag[:, :, 1:].square())
            * (real[:, :, :-1].square() + imag[:, :, :-1].square())
            + numerical_eps
        )
        measured_cos = cross_real / cross_norm
        measured_sin = cross_imag / cross_norm

        # torch.conv1d applies cross-correlation.  With the positive-sine
        # analysis kernel used above, a matched sinusoid therefore rotates by
        # -2*pi*f*hop/sample_rate from one frame to the next.
        expected = (
            -2.0
            * math.pi
            * center_hz
            * (float(self.hop_length) / float(self.sample_rate))
        )[None, :, None]
        expected_cos = torch.cos(expected)
        expected_sin = torch.sin(expected)
        residual_cos = (
            measured_cos * expected_cos + measured_sin * expected_sin
        )
        residual_sin = (
            measured_sin * expected_cos - measured_cos * expected_sin
        )

        reference = magnitude.mean(dim=(1, 2), keepdim=True)
        relative_amplitude = magnitude / (
            magnitude + 0.10 * reference + numerical_eps
        )
        # sqrt(x) has an infinite derivative at x=0. Silent/padded regions
        # produce exact zeros here, which made the first backward pass write
        # NaN gradients into the learnable Gabor parameters. Clamp the product
        # before sqrt so both the forward value and its derivative stay finite.
        reliability_product = (
            relative_amplitude[:, :, 1:]
            * relative_amplitude[:, :, :-1]
        )
        reliability = torch.sqrt(
            reliability_product.clamp_min(GABOR_RELIABILITY_FLOOR)
        )
        residual_cos = F.pad(reliability * residual_cos, (1, 0))
        residual_sin = F.pad(reliability * residual_sin, (1, 0))
        return torch.stack([residual_cos, residual_sin], dim=1).permute(
            0, 1, 3, 2
        )

    def forward(
        self, waveform: torch.Tensor, lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        waveform = masked_peak_normalize(waveform, lengths).unsqueeze(1)
        short_real, short_imag, _ = self._response(waveform, scale_index=0)
        long_real, long_imag, center_hz = self._response(
            waveform, scale_index=1
        )
        short_log_energy = torch.log1p(
            short_real.square() + short_imag.square()
        )
        long_log_energy = torch.log1p(
            long_real.square() + long_imag.square()
        )
        log_energies = torch.stack(
            [short_log_energy, long_log_energy], dim=1
        ).permute(0, 1, 3, 2)
        residual_phase = self._residual_phase(
            long_real, long_imag, center_hz
        )
        base_features = torch.cat(
            [log_energies, residual_phase], dim=1
        ).contiguous()

        frame_lengths = torch.div(
            lengths.long(), self.hop_length, rounding_mode="floor"
        ) + 1
        frame_lengths = frame_lengths.clamp(
            min=1, max=base_features.size(2)
        )
        mask = make_valid_mask(
            frame_lengths, base_features.size(2)
        )[:, None, :, None]
        mask = mask.to(base_features.dtype)
        return base_features * mask, log_energies * mask, frame_lengths


class SpectroTemporalModulationBank(nn.Module):
    """
    Explicit complex 2-D Gabor modulation filters on Gabor-band log energy.

    Temporal rates model envelope fluctuations; signed spectral rates model
    upward/downward spectro-temporal orientation.  Both raw response magnitude
    and locally normalized modulation depth are retained.
    """

    def __init__(
        self,
        sample_rate: int,
        hop_length: int,
        modulation_channels: int = 24,
        time_window: int = 31,
        frequency_window: int = 9,
    ) -> None:
        super().__init__()
        if time_window % 2 == 0 or frequency_window % 2 == 0:
            raise ValueError("Modulation windows must be odd.")
        self.time_window = int(time_window)
        self.frequency_window = int(frequency_window)
        self.frame_period = float(hop_length) / float(sample_rate)

        initial_temporal_hz = torch.tensor(
            [2, 4, 8, 16, 4, 4, 8, 8, 8, 8, 16, 16],
            dtype=torch.float32,
        )
        initial_spectral_rate = torch.tensor(
            [0, 0, 0, 0, 0.15, -0.15, 0.15, -0.15,
             0.30, -0.30, 0.30, -0.30],
            dtype=torch.float32,
        )
        self.temporal_rate_min = 0.5
        self.temporal_rate_max = 20.0
        temporal_ratio = (
            (initial_temporal_hz - self.temporal_rate_min)
            / (self.temporal_rate_max - self.temporal_rate_min)
        ).clamp(1.0e-4, 1.0 - 1.0e-4)
        self.temporal_rate_logits = nn.Parameter(torch.logit(temporal_ratio))

        self.spectral_rate_max = 0.45
        spectral_ratio = (
            initial_spectral_rate / self.spectral_rate_max
        ).clamp(-0.999, 0.999)
        self.spectral_rate_raw = nn.Parameter(torch.atanh(spectral_ratio))

        initial_sigma_t = torch.tensor(
            [0.20, 0.14, 0.08, 0.045, 0.14, 0.14,
             0.08, 0.08, 0.08, 0.08, 0.045, 0.045],
            dtype=torch.float32,
        )
        self.sigma_t_min = 0.024
        self.sigma_t_max = 0.240
        sigma_t_ratio = (
            (initial_sigma_t - self.sigma_t_min)
            / (self.sigma_t_max - self.sigma_t_min)
        ).clamp(1.0e-4, 1.0 - 1.0e-4)
        self.sigma_t_logits = nn.Parameter(torch.logit(sigma_t_ratio))

        initial_sigma_f = torch.tensor(
            [3.0, 3.0, 2.5, 2.0, 3.0, 3.0,
             2.5, 2.5, 2.0, 2.0, 1.5, 1.5],
            dtype=torch.float32,
        )
        self.sigma_f_min = 0.75
        self.sigma_f_max = 4.00
        sigma_f_ratio = (
            (initial_sigma_f - self.sigma_f_min)
            / (self.sigma_f_max - self.sigma_f_min)
        ).clamp(1.0e-4, 1.0 - 1.0e-4)
        self.sigma_f_logits = nn.Parameter(torch.logit(sigma_f_ratio))

        time_axis = (
            torch.arange(self.time_window, dtype=torch.float32)
            - (self.time_window - 1.0) / 2.0
        ) * self.frame_period
        frequency_axis = (
            torch.arange(self.frequency_window, dtype=torch.float32)
            - (self.frequency_window - 1.0) / 2.0
        )
        self.register_buffer("modulation_time_axis", time_axis, persistent=False)
        self.register_buffer(
            "modulation_frequency_axis", frequency_axis, persistent=False
        )

        input_channels = 2 * initial_temporal_hz.numel()
        groups = max(1, math.gcd(modulation_channels, 8))
        self.projection = nn.Sequential(
            nn.Conv2d(
                input_channels,
                modulation_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.GroupNorm(groups, modulation_channels),
            nn.GELU(),
        )

    def _kernels(
        self, dtype: torch.dtype, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        time = self.modulation_time_axis.to(
            device=device, dtype=dtype
        )[None, :, None]
        frequency = self.modulation_frequency_axis.to(
            device=device, dtype=dtype
        )[None, None, :]
        temporal_rate = self.temporal_rate_min + (
            self.temporal_rate_max - self.temporal_rate_min
        ) * torch.sigmoid(self.temporal_rate_logits.to(dtype=dtype))
        spectral_rate = self.spectral_rate_max * torch.tanh(
            self.spectral_rate_raw.to(dtype=dtype)
        )
        sigma_t = self.sigma_t_min + (
            self.sigma_t_max - self.sigma_t_min
        ) * torch.sigmoid(self.sigma_t_logits.to(dtype=dtype))
        sigma_f = self.sigma_f_min + (
            self.sigma_f_max - self.sigma_f_min
        ) * torch.sigmoid(self.sigma_f_logits.to(dtype=dtype))

        envelope = torch.exp(
            -0.5
            * (
                (time / sigma_t[:, None, None]).square()
                + (frequency / sigma_f[:, None, None]).square()
            )
        )
        phase = 2.0 * math.pi * (
            temporal_rate[:, None, None] * time
            + spectral_rate[:, None, None] * frequency
        )
        real = envelope * torch.cos(phase)
        imag = envelope * torch.sin(phase)
        env_sum = envelope.sum(dim=(1, 2), keepdim=True).clamp_min(EPS)
        real = real - envelope * real.sum(
            dim=(1, 2), keepdim=True
        ) / env_sum
        imag = imag - envelope * imag.sum(
            dim=(1, 2), keepdim=True
        ) / env_sum
        norm = torch.sqrt(
            real.square().sum(dim=(1, 2), keepdim=True)
            + imag.square().sum(dim=(1, 2), keepdim=True)
            + EPS
        )
        return (real / norm)[:, None], (imag / norm)[:, None]

    def forward(self, log_energies: torch.Tensor) -> torch.Tensor:
        energy = log_energies.mean(dim=1, keepdim=True)
        numerical_eps = max(EPS, torch.finfo(energy.dtype).tiny)
        real_kernel, imag_kernel = self._kernels(
            energy.dtype, energy.device
        )
        padding = (self.time_window // 2, self.frequency_window // 2)
        response_real = F.conv2d(energy, real_kernel, padding=padding)
        response_imag = F.conv2d(energy, imag_kernel, padding=padding)
        # Subtract the numerical floor so an exactly zero response remains
        # exactly zero; otherwise padded regions would acquire false depth.
        response_power = response_real.square() + response_imag.square()
        magnitude = (
            torch.sqrt(response_power + numerical_eps)
            - math.sqrt(numerical_eps)
        ).clamp_min(0.0)
        local_energy = F.avg_pool2d(
            energy,
            kernel_size=(self.time_window, self.frequency_window),
            stride=1,
            padding=padding,
            count_include_pad=False,
        )
        log_magnitude = torch.log1p(magnitude)
        # A 1e-8 denominator is numerically valid in the forward pass but can
        # amplify gradients by ~1e8 in near-silent regions. Such regions do not
        # carry reliable modulation evidence, so use a meaningful energy floor
        # and bound the ratio before log compression.
        energy_denominator = local_energy.clamp_min(
            MODULATION_ENERGY_FLOOR
        )
        modulation_ratio = (
            magnitude / energy_denominator
        ).clamp(max=MAX_MODULATION_RATIO)
        modulation_depth = torch.log1p(modulation_ratio)
        return self.projection(
            torch.cat([log_magnitude, modulation_depth], dim=1)
        )


class LearnableComplexGaborFilterbank(nn.Module):
    """
    One unified Gabor frontend, not three late-fusion model streams.

    It internally combines:
      - short/long waveform-domain Gabor-band log energy,
      - reliability-weighted residual phase,
      - explicit 2-D spectro-temporal modulation responses.

    The combined map is then consumed by exactly one TimeFrequencyEncoder.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_filters: int = 64,
        kernel_size: int = 512,
        hop_length: int = 256,
        f_min: float = 50.0,
        f_max: Optional[float] = None,
        base_channels: int = 16,
        modulation_channels: int = 24,
    ) -> None:
        super().__init__()
        maximum_frequency = float(
            f_max or (sample_rate / 2.0 - 100.0)
        )
        self.analysis = OrderedMultiScaleComplexGaborAnalysis(
            sample_rate=sample_rate,
            n_filters=n_filters,
            short_kernel_size=kernel_size,
            hop_length=hop_length,
            f_min=f_min,
            f_max=maximum_frequency,
        )
        base_groups = max(1, math.gcd(base_channels, 8))
        self.base_projection = nn.Sequential(
            nn.Conv2d(4, base_channels, kernel_size=1, bias=False),
            nn.GroupNorm(base_groups, base_channels),
            nn.GELU(),
        )
        self.modulation = SpectroTemporalModulationBank(
            sample_rate=sample_rate,
            hop_length=hop_length,
            modulation_channels=modulation_channels,
        )
        self.output_channels = int(base_channels + modulation_channels)

    def forward(
        self, waveform: torch.Tensor, lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        base_features, log_energies, frame_lengths = self.analysis(
            waveform, lengths
        )
        base_map = self.base_projection(base_features)
        modulation_map = self.modulation(log_energies)
        features = torch.cat([base_map, modulation_map], dim=1)
        mask = make_valid_mask(
            frame_lengths, features.size(2)
        )[:, None, :, None]
        return features * mask.to(features.dtype), frame_lengths


def sample_stft_on_gabor_grid(
    stft_map: torch.Tensor,
    gabor_center_hz: torch.Tensor,
    sample_rate: int,
) -> torch.Tensor:
    """
    Differentiably sample a linear-frequency STFT map at Gabor centre frequencies.

    The input and output layouts are [B,C,T,F].  Using the current learnable
    Gabor centres makes every output column refer to the same physical
    frequency in both acoustic domains before local 2-D fusion.
    """
    if stft_map.dim() != 4 or stft_map.size(1) != 3:
        raise ValueError(
            f"stft_map must be [B,3,T,F], got {tuple(stft_map.shape)}."
        )
    if gabor_center_hz.dim() != 1:
        raise ValueError(
            "gabor_center_hz must be one-dimensional, got "
            f"{tuple(gabor_center_hz.shape)}."
        )
    batch_size, _, time_steps, _ = stft_map.shape
    nyquist = float(sample_rate) / 2.0
    frequency_coordinates = (
        2.0 * gabor_center_hz.to(device=stft_map.device, dtype=stft_map.dtype)
        / nyquist
        - 1.0
    ).clamp(-1.0, 1.0)
    time_coordinates = torch.linspace(
        -1.0,
        1.0,
        time_steps,
        device=stft_map.device,
        dtype=stft_map.dtype,
    )
    grid_x = frequency_coordinates.view(1, 1, -1).expand(
        batch_size, time_steps, -1
    )
    grid_y = time_coordinates.view(1, -1, 1).expand(
        batch_size, -1, frequency_coordinates.numel()
    )
    sampling_grid = torch.stack([grid_x, grid_y], dim=-1)
    sampled = F.grid_sample(
        stft_map,
        sampling_grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    # Interpolation can shorten the [cos(phi), sin(phi)] vector. Restore its
    # unit-vector interpretation before cross-domain interaction.
    phase_norm = torch.sqrt(
        sampled[:, 1:2].square() + sampled[:, 2:3].square() + EPS
    )
    return torch.cat(
        [
            sampled[:, 0:1],
            sampled[:, 1:2] / phase_norm,
            sampled[:, 2:3] / phase_norm,
        ],
        dim=1,
    )


class SingleDomain2DAdapter(nn.Module):
    """Map one acoustic representation to the shared local-map channel width."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        groups = max(1, math.gcd(output_channels, 8))
        self.network = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups, output_channels),
            nn.GELU(),
            nn.Conv2d(
                output_channels,
                output_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(groups, output_channels),
            nn.GELU(),
        )

    def forward(
        self, features: torch.Tensor, frame_lengths: torch.Tensor
    ) -> torch.Tensor:
        adapted = self.network(features)
        mask = make_valid_mask(
            frame_lengths, adapted.size(2)
        )[:, None, :, None]
        return adapted * mask.to(adapted.dtype)


class LocalCrossDomain2DFusion(nn.Module):
    """
    Local gated STFT--Gabor interaction on an aligned time-frequency grid.

    S and G are first projected to a common channel space.  At every local
    time-frequency neighbourhood, the module uses [S, G, S*G, |S-G|] to learn
    (i) a two-domain reliability gate and (ii) a residual interaction map:

        A_2D = GN(w_s*S + w_g*G + Phi_3x3(S,G,S*G,|S-G|)).

    Frequency aggregation is deliberately performed only after this operation.
    """

    def __init__(
        self,
        stft_channels: int,
        gabor_channels: int,
        fusion_channels: int,
        dropout: float,
    ) -> None:
        super().__init__()
        groups = max(1, math.gcd(fusion_channels, 8))
        self.stft_projection = nn.Sequential(
            nn.Conv2d(stft_channels, fusion_channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups, fusion_channels),
            nn.GELU(),
        )
        self.gabor_projection = nn.Sequential(
            nn.Conv2d(gabor_channels, fusion_channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups, fusion_channels),
            nn.GELU(),
        )
        interaction_channels = 4 * fusion_channels
        self.local_interaction = nn.Sequential(
            nn.Conv2d(
                interaction_channels,
                fusion_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(groups, fusion_channels),
            nn.GELU(),
            nn.Conv2d(
                fusion_channels,
                fusion_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(groups, fusion_channels),
            nn.GELU(),
            nn.Dropout2d(dropout),
        )
        self.domain_gate = nn.Conv2d(
            interaction_channels, 2, kernel_size=3, padding=1
        )
        self.output_norm = nn.GroupNorm(groups, fusion_channels)

    def forward(
        self,
        aligned_stft: torch.Tensor,
        gabor_map: torch.Tensor,
        frame_lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        stft_grid_shape = (
            aligned_stft.size(0),
            aligned_stft.size(2),
            aligned_stft.size(3),
        )
        gabor_grid_shape = (
            gabor_map.size(0),
            gabor_map.size(2),
            gabor_map.size(3),
        )
        if stft_grid_shape != gabor_grid_shape:
            raise RuntimeError(
                "Aligned STFT and Gabor maps must share [B,T,F], got "
                f"{tuple(aligned_stft.shape)} and {tuple(gabor_map.shape)}."
            )
        stft_hidden = self.stft_projection(aligned_stft)
        gabor_hidden = self.gabor_projection(gabor_map)
        interaction = torch.cat(
            [
                stft_hidden,
                gabor_hidden,
                stft_hidden * gabor_hidden,
                torch.abs(stft_hidden - gabor_hidden),
            ],
            dim=1,
        )
        domain_weights = torch.softmax(self.domain_gate(interaction), dim=1)
        gated_residual = (
            domain_weights[:, 0:1] * stft_hidden
            + domain_weights[:, 1:2] * gabor_hidden
        )
        fused_map = self.output_norm(
            gated_residual + self.local_interaction(interaction)
        )
        mask = make_valid_mask(
            frame_lengths, fused_map.size(2)
        )[:, None, :, None]
        mask = mask.to(fused_map.dtype)
        return fused_map * mask, domain_weights * mask


class TimeFrequencyEncoder(nn.Module):
    """
    Aggregate a 2-D acoustic map and expose one 512-D vector per frame.

    The intermediate 2-D channel width is kept independent of sequence_dim so
    a 512-D acoustic branch does not require a prohibitively large [T,F,512]
    activation map.
    """

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        map_channels: int,
        sequence_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        groups_1 = max(1, math.gcd(hidden_channels, 8))
        groups_2 = max(1, math.gcd(map_channels, 8))
        self.network = nn.Sequential(
            nn.Conv2d(
                input_channels,
                hidden_channels,
                kernel_size=(5, 5),
                stride=(2, 1),
                padding=(2, 2),
                bias=False,
            ),
            nn.GroupNorm(groups_1, hidden_channels),
            nn.GELU(),
            nn.Conv2d(
                hidden_channels,
                map_channels,
                kernel_size=(3, 3),
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(groups_2, map_channels),
            nn.GELU(),
            nn.Dropout2d(dropout),
        )
        self.frequency_score = nn.Conv2d(map_channels, 1, kernel_size=1)
        self.sequence_projection = nn.Linear(map_channels, sequence_dim)
        self.output_norm = nn.LayerNorm(sequence_dim)

    @staticmethod
    def output_lengths(frame_lengths: torch.Tensor) -> torch.Tensor:
        return torch.div(frame_lengths.long() + 1, 2, rounding_mode="floor")

    def forward(
        self, features: torch.Tensor, frame_lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        encoded = self.network(features)  # [B,D,T,F]
        output_lengths = self.output_lengths(frame_lengths).clamp(
            min=1, max=encoded.size(2)
        )
        time_mask = make_valid_mask(output_lengths, encoded.size(2))
        encoded = encoded * time_mask[:, None, :, None].to(encoded.dtype)

        frequency_logits = self.frequency_score(encoded).squeeze(1)  # [B,T,F]
        frequency_weights = torch.softmax(frequency_logits, dim=-1)
        sequence = torch.einsum("bdtf,btf->btd", encoded, frequency_weights)
        sequence = self.sequence_projection(sequence)
        sequence = self.output_norm(sequence)
        sequence = sequence * time_mask.unsqueeze(-1).to(sequence.dtype)
        return sequence, output_lengths, frequency_weights


def align_sequence_to_acoustic_time(
    source: torch.Tensor,
    source_lengths: torch.Tensor,
    target_max_length: int,
    target_lengths: torch.Tensor,
) -> torch.Tensor:
    """
    Interpolate only each sample's valid SSL region.  Batch padding is never
    treated as content.
    """
    aligned_items = []
    for index in range(source.size(0)):
        source_length = int(
            source_lengths[index].clamp(min=1, max=source.size(1)).item()
        )
        target_length = int(
            target_lengths[index].clamp(min=1, max=target_max_length).item()
        )
        valid_source = source[index : index + 1, :source_length].transpose(1, 2)
        aligned = F.interpolate(
            valid_source,
            size=target_length,
            mode="linear",
            align_corners=False,
        ).transpose(1, 2).squeeze(0)
        if target_length < target_max_length:
            aligned = F.pad(aligned, (0, 0, 0, target_max_length - target_length))
        aligned_items.append(aligned)
    return torch.stack(aligned_items, dim=0)


class ConformerConvModule(nn.Module):
    def __init__(self, dim: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("Conformer convolution kernel must be odd.")
        self.pointwise_in = nn.Conv1d(dim, 2 * dim, kernel_size=1)
        self.depthwise = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=dim,
        )
        self.pointwise_out = nn.Conv1d(dim, dim, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, sequence: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        sequence = sequence * valid_mask.unsqueeze(-1).to(sequence.dtype)
        x = sequence.transpose(1, 2)
        x = F.glu(self.pointwise_in(x), dim=1)
        x = self.depthwise(x)
        x = F.silu(x)
        x = self.pointwise_out(x).transpose(1, 2)
        x = self.dropout(x)
        return x * valid_mask.unsqueeze(-1).to(x.dtype)


class FeedForwardModule(nn.Module):
    def __init__(self, dim: int, expansion: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(dim, expansion * dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(expansion * dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        return self.network(sequence)


class ConformerBlock(nn.Module):
    """Macaron FFN -> MHSA -> depthwise convolution -> Macaron FFN."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        conv_kernel: int,
        dropout: float,
        ff_expansion: int = 4,
    ) -> None:
        super().__init__()
        self.ffn_1_norm = nn.LayerNorm(dim)
        self.ffn_1 = FeedForwardModule(dim, ff_expansion, dropout)
        self.attention_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.conv_norm = nn.LayerNorm(dim)
        self.conv = ConformerConvModule(dim, conv_kernel, dropout)
        self.ffn_2_norm = nn.LayerNorm(dim)
        self.ffn_2 = FeedForwardModule(dim, ff_expansion, dropout)
        self.output_norm = nn.LayerNorm(dim)

    def forward(self, sequence: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        mask = valid_mask.unsqueeze(-1).to(sequence.dtype)
        sequence = sequence * mask
        sequence = sequence + 0.5 * self.ffn_1(self.ffn_1_norm(sequence))
        sequence = sequence * mask

        normalized = self.attention_norm(sequence)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=~valid_mask,
            need_weights=False,
        )
        sequence = sequence + self.attention_dropout(attended)
        sequence = sequence * mask

        sequence = sequence + self.conv(self.conv_norm(sequence), valid_mask)
        sequence = sequence * mask
        sequence = sequence + 0.5 * self.ffn_2(self.ffn_2_norm(sequence))
        sequence = self.output_norm(sequence) * mask
        return sequence


class ProtectedAcousticSSLFusion(nn.Module):
    """
    Preserve SSL as the identity path and add a frame-reliability-gated
    acoustic correction.

        Z_t = LN(H_ssl,t + r_t * Delta(A_t, H_ssl,t)).

    The gate is initialized to 0.1, so full-mode training starts near the SSL
    representation instead of destroying it with a randomly initialized
    1024->512 compression.  This reduces, but cannot mathematically eliminate,
    negative transfer relative to an independently trained SSL-only model.
    """

    def __init__(self, dim: int, dropout: float, initial_gate: float = 0.10) -> None:
        super().__init__()
        self.update = nn.Sequential(
            nn.Linear(4 * dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.reliability_gate = nn.Sequential(
            nn.Linear(2 * dim, dim // 4),
            nn.GELU(),
            nn.Linear(dim // 4, 1),
        )
        final_gate_layer = self.reliability_gate[-1]
        nn.init.zeros_(final_gate_layer.weight)
        nn.init.constant_(
            final_gate_layer.bias,
            math.log(initial_gate / (1.0 - initial_gate)),
        )
        self.output_norm = nn.LayerNorm(dim)

    def forward(
        self,
        acoustic: torch.Tensor,
        ssl: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if acoustic.shape != ssl.shape:
            raise RuntimeError(
                "Protected acoustic/SSL fusion requires equal [B,T,D] shapes, "
                f"got {tuple(acoustic.shape)} and {tuple(ssl.shape)}."
            )
        interaction = torch.cat(
            [acoustic, ssl, acoustic * ssl, torch.abs(acoustic - ssl)],
            dim=-1,
        )
        acoustic_update = self.update(interaction)
        reliability = torch.sigmoid(
            self.reliability_gate(torch.cat([acoustic, ssl], dim=-1))
        )
        fused = self.output_norm(ssl + reliability * acoustic_update)
        mask = valid_mask.unsqueeze(-1).to(fused.dtype)
        return fused * mask, reliability * mask


@dataclass
class ModelConfig:
    architecture_version: str = ARCHITECTURE_VERSION
    sample_rate: int = 16000
    n_fft: int = 512
    hop_length: int = 256
    gabor_filters: int = 64
    branch_hidden: int = 32
    fusion_channels: int = 64
    tf_map_dim: int = 64
    acoustic_dim: int = DEFAULT_ACOUSTIC_FEATURE_DIM
    ssl_dim: int = 768
    ssl_projected_dim: int = DEFAULT_SSL_FEATURE_DIM
    conformer_dim: int = 512
    conformer_layers: int = 4
    conformer_heads: int = 8
    conformer_conv_kernel: int = 31
    bilstm_layers: int = 2
    temporal_model: str = "conformer"
    pooling: str = "attention"
    dropout: float = 0.10
    use_ssl: bool = True
    feature_type: str = "full"


def model_config_from_dict(values: Dict[str, object]) -> ModelConfig:
    """Load checkpoints created by this local-2D 512-D architecture only."""
    normalized = dict(values)
    version = normalized.get("architecture_version")
    if version != ARCHITECTURE_VERSION:
        raise ValueError(
            "This checkpoint belongs to another architecture. "
            f"expected architecture_version={ARCHITECTURE_VERSION!r}, "
            f"got {version!r}. Retrain instead of loading old frame-fusion weights."
        )
    feature_type = str(normalized.get("feature_type"))
    if feature_type not in FEATURE_TYPES:
        raise ValueError(
            f"Unsupported checkpoint feature_type={feature_type!r}; "
            f"expected one of {FEATURE_TYPES}."
        )
    expected_use_ssl = feature_type in SSL_FEATURE_TYPES
    if bool(normalized.get("use_ssl")) != expected_use_ssl:
        raise ValueError(
            "Inconsistent checkpoint config: "
            f"feature_type={feature_type!r} requires use_ssl={expected_use_ssl}."
        )
    return ModelConfig(**normalized)


class GSINet(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.architecture_version != ARCHITECTURE_VERSION:
            raise ValueError("Unsupported architecture_version.")
        if config.feature_type not in FEATURE_TYPES:
            raise ValueError(
                f"feature_type must be one of {FEATURE_TYPES}, "
                f"got {config.feature_type!r}."
            )
        expected_use_ssl = config.feature_type in SSL_FEATURE_TYPES
        if config.use_ssl != expected_use_ssl:
            raise ValueError(
                f"feature_type={config.feature_type!r} requires "
                f"use_ssl={expected_use_ssl}, got {config.use_ssl}."
            )
        if config.acoustic_dim != config.ssl_projected_dim:
            raise ValueError(
                "Balanced protected fusion requires acoustic_dim == "
                f"ssl_projected_dim, got {config.acoustic_dim} and "
                f"{config.ssl_projected_dim}."
            )
        if config.temporal_model not in {"none", "conformer", "bilstm"}:
            raise ValueError(
                "temporal_model must be none, conformer, or bilstm."
            )
        if config.pooling not in {"mean", "attention"}:
            raise ValueError("pooling must be mean or attention.")

        self.config = config
        self.use_stft = config.feature_type in {"stft", "combined", "full"}
        self.use_gabor = config.feature_type in {"gabor", "combined", "full"}
        self.use_acoustic = self.use_stft or self.use_gabor

        self.stft = (
            PhaseAwareSTFT(config.n_fft, config.hop_length)
            if self.use_stft
            else None
        )
        self.gabor = (
            LearnableComplexGaborFilterbank(
                sample_rate=config.sample_rate,
                n_filters=config.gabor_filters,
                kernel_size=config.n_fft,
                hop_length=config.hop_length,
            )
            if self.use_gabor
            else None
        )

        if self.use_stft and self.use_gabor:
            self.local_acoustic_fusion = LocalCrossDomain2DFusion(
                stft_channels=3,
                gabor_channels=self.gabor.output_channels,
                fusion_channels=config.fusion_channels,
                dropout=config.dropout,
            )
            self.single_domain_adapter = None
        elif self.use_stft:
            self.local_acoustic_fusion = None
            self.single_domain_adapter = SingleDomain2DAdapter(
                3, config.fusion_channels
            )
        elif self.use_gabor:
            self.local_acoustic_fusion = None
            self.single_domain_adapter = SingleDomain2DAdapter(
                self.gabor.output_channels, config.fusion_channels
            )
        else:
            self.local_acoustic_fusion = None
            self.single_domain_adapter = None

        self.acoustic_encoder = (
            TimeFrequencyEncoder(
                input_channels=config.fusion_channels,
                hidden_channels=config.branch_hidden,
                map_channels=config.tf_map_dim,
                sequence_dim=config.acoustic_dim,
                dropout=config.dropout,
            )
            if self.use_acoustic
            else None
        )

        self.ssl_projection = (
            nn.Sequential(
                nn.Linear(config.ssl_dim, config.ssl_projected_dim),
                nn.LayerNorm(config.ssl_projected_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            if config.use_ssl
            else None
        )
        self.protected_acoustic_ssl_fusion = (
            ProtectedAcousticSSLFusion(
                dim=config.acoustic_dim,
                dropout=config.dropout,
            )
            if config.feature_type == "full"
            else None
        )

        # Every feature configuration presents one balanced 512-D sequence to
        # the same backend projection.
        self.backend_projection = nn.Sequential(
            nn.Linear(config.acoustic_dim, config.conformer_dim),
            nn.LayerNorm(config.conformer_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )

        self.conformer = None
        self.bilstm = None
        if config.temporal_model == "conformer":
            self.conformer = nn.ModuleList(
                [
                    ConformerBlock(
                        dim=config.conformer_dim,
                        num_heads=config.conformer_heads,
                        conv_kernel=config.conformer_conv_kernel,
                        dropout=config.dropout,
                    )
                    for _ in range(config.conformer_layers)
                ]
            )
        elif config.temporal_model == "bilstm":
            if config.conformer_dim % 2 != 0:
                raise ValueError(
                    "conformer_dim/backend dimension must be even for BiLSTM."
                )
            self.bilstm = nn.LSTM(
                input_size=config.conformer_dim,
                hidden_size=config.conformer_dim // 2,
                num_layers=config.bilstm_layers,
                dropout=config.dropout if config.bilstm_layers > 1 else 0.0,
                bidirectional=True,
                batch_first=True,
            )

        self.frame_score_head = nn.Linear(config.conformer_dim, 1)
        self.attention_head = (
            nn.Sequential(
                nn.Linear(config.conformer_dim, config.conformer_dim // 2),
                nn.Tanh(),
                nn.Linear(config.conformer_dim // 2, 1),
            )
            if config.pooling == "attention"
            else None
        )

    def forward(
        self,
        waveform: torch.Tensor,
        wave_lengths: torch.Tensor,
        ssl: Optional[torch.Tensor] = None,
        ssl_lengths: Optional[torch.Tensor] = None,
        return_details: bool = False,
    ):
        sequence_lengths: Optional[torch.Tensor] = None
        stft_map = stft_frame_lengths = None
        gabor_map = gabor_frame_lengths = None
        aligned_stft_map = acoustic_map = None
        local_domain_weights = acoustic_frequency_weights = None
        acoustic_sequence = aligned_ssl = None

        if self.use_stft:
            if self.stft is None:
                raise RuntimeError("STFT frontend was not initialized.")
            stft_map, stft_frame_lengths = self.stft(waveform, wave_lengths)
        if self.use_gabor:
            if self.gabor is None:
                raise RuntimeError("Gabor frontend was not initialized.")
            gabor_map, gabor_frame_lengths = self.gabor(waveform, wave_lengths)

        if self.use_stft and self.use_gabor:
            if stft_map.size(2) != gabor_map.size(2):
                raise RuntimeError(
                    "STFT/Gabor frame counts differ: "
                    f"{stft_map.size(2)} vs {gabor_map.size(2)}."
                )
            if not torch.equal(stft_frame_lengths, gabor_frame_lengths):
                raise RuntimeError("STFT/Gabor valid frame lengths differ.")
            center_hz = self.gabor.analysis.center_frequencies_hz(
                stft_map.dtype, stft_map.device
            )
            aligned_stft_map = sample_stft_on_gabor_grid(
                stft_map, center_hz, self.config.sample_rate
            )
            acoustic_map, local_domain_weights = self.local_acoustic_fusion(
                aligned_stft_map, gabor_map, stft_frame_lengths
            )
            acoustic_frame_lengths = stft_frame_lengths
        elif self.use_stft:
            acoustic_map = self.single_domain_adapter(
                stft_map, stft_frame_lengths
            )
            acoustic_frame_lengths = stft_frame_lengths
        elif self.use_gabor:
            acoustic_map = self.single_domain_adapter(
                gabor_map, gabor_frame_lengths
            )
            acoustic_frame_lengths = gabor_frame_lengths
        else:
            acoustic_frame_lengths = None

        if self.use_acoustic:
            if self.acoustic_encoder is None or acoustic_map is None:
                raise RuntimeError("Acoustic encoder input was not constructed.")
            (
                acoustic_sequence,
                sequence_lengths,
                acoustic_frequency_weights,
            ) = self.acoustic_encoder(acoustic_map, acoustic_frame_lengths)
            if acoustic_sequence.size(-1) != self.config.acoustic_dim:
                raise RuntimeError("Acoustic sequence is not 512-D as configured.")

        if self.config.use_ssl:
            if ssl is None or ssl_lengths is None or self.ssl_projection is None:
                raise ValueError("This checkpoint requires SSL features.")
            if ssl.dim() != 3 or ssl.size(-1) != self.config.ssl_dim:
                raise ValueError(
                    f"SSL must be [B,T,{self.config.ssl_dim}], got {tuple(ssl.shape)}."
                )
            if sequence_lengths is None:
                acoustic_frame_lengths = torch.div(
                    wave_lengths.long(),
                    self.config.hop_length,
                    rounding_mode="floor",
                ) + 1
                acoustic_max_frames = (
                    waveform.size(1) // self.config.hop_length + 1
                )
                acoustic_max_length = (acoustic_max_frames + 1) // 2
                sequence_lengths = TimeFrequencyEncoder.output_lengths(
                    acoustic_frame_lengths
                ).clamp(min=1, max=acoustic_max_length)
                target_max_length = acoustic_max_length
            else:
                target_max_length = acoustic_sequence.size(1)
            aligned_ssl = align_sequence_to_acoustic_time(
                ssl,
                ssl_lengths,
                target_max_length=target_max_length,
                target_lengths=sequence_lengths,
            )
            aligned_ssl = self.ssl_projection(aligned_ssl)
            if aligned_ssl.size(-1) != self.config.ssl_projected_dim:
                raise RuntimeError("Projected SSL sequence is not 512-D.")
        elif ssl is not None:
            raise ValueError(
                f"feature_type={self.config.feature_type!r} received unexpected "
                "SSL features."
            )

        if sequence_lengths is None:
            raise RuntimeError("No active feature sequence.")
        target_time = (
            acoustic_sequence.size(1)
            if acoustic_sequence is not None
            else aligned_ssl.size(1)
        )
        valid_mask = make_valid_mask(sequence_lengths, target_time)

        acoustic_ssl_gate = None
        if self.config.feature_type == "full":
            if (
                acoustic_sequence is None
                or aligned_ssl is None
                or self.protected_acoustic_ssl_fusion is None
            ):
                raise RuntimeError("Full-mode protected fusion inputs are missing.")
            model_sequence, acoustic_ssl_gate = (
                self.protected_acoustic_ssl_fusion(
                    acoustic_sequence, aligned_ssl, valid_mask
                )
            )
        elif acoustic_sequence is not None:
            model_sequence = acoustic_sequence
        elif aligned_ssl is not None:
            model_sequence = aligned_ssl
        else:
            raise RuntimeError("No sequence reached the temporal backend.")

        backend_input = self.backend_projection(model_sequence)
        backend_input = backend_input * valid_mask.unsqueeze(-1).to(
            backend_input.dtype
        )

        if self.config.temporal_model == "conformer":
            position = sinusoidal_position_encoding(
                backend_input.size(1),
                backend_input.size(2),
                backend_input.device,
                backend_input.dtype,
            )
            hidden = (
                backend_input + position
            ) * valid_mask.unsqueeze(-1).to(backend_input.dtype)
            for block in self.conformer:
                hidden = block(hidden, valid_mask)
        elif self.config.temporal_model == "bilstm":
            packed = pack_padded_sequence(
                backend_input,
                sequence_lengths.detach().cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            packed_hidden, _ = self.bilstm(packed)
            hidden, _ = pad_packed_sequence(
                packed_hidden,
                batch_first=True,
                total_length=backend_input.size(1),
            )
            hidden = hidden * valid_mask.unsqueeze(-1).to(hidden.dtype)
        else:
            hidden = backend_input

        frame_scores = torch.sigmoid(self.frame_score_head(hidden).squeeze(-1))
        if self.config.pooling == "attention":
            attention_logits = self.attention_head(hidden).squeeze(-1)
            attention_logits = attention_logits.masked_fill(
                ~valid_mask, torch.finfo(attention_logits.dtype).min
            )
            pooling_weights = torch.softmax(attention_logits, dim=1)
        else:
            pooling_weights = valid_mask.to(frame_scores.dtype)
            pooling_weights = pooling_weights / pooling_weights.sum(
                dim=1, keepdim=True
            ).clamp_min(1.0)
        stoi_prediction = (pooling_weights * frame_scores).sum(dim=1)

        if not return_details:
            return stoi_prediction
        local_frame_domain_weights = (
            None
            if local_domain_weights is None
            else local_domain_weights.mean(dim=-1)
        )
        local_sample_domain_weights = None
        if local_frame_domain_weights is not None:
            local_gate_mask = make_valid_mask(
                stft_frame_lengths, local_frame_domain_weights.size(2)
            )[:, None, :]
            weighted_gate_sum = (
                local_frame_domain_weights
                * local_gate_mask.to(local_frame_domain_weights.dtype)
            ).sum(dim=2)
            local_sample_domain_weights = weighted_gate_sum / (
                local_gate_mask.sum(dim=2).clamp_min(1).to(
                    local_frame_domain_weights.dtype
                )
            )
        return {
            "stoi": stoi_prediction,
            "frame_scores": frame_scores,
            "attention_weights": pooling_weights,
            "valid_mask": valid_mask,
            "sequence_lengths": sequence_lengths,
            "stft_map": stft_map,
            "gabor_map": gabor_map,
            "aligned_stft_map": aligned_stft_map,
            "acoustic_map": acoustic_map,
            "local_domain_weights": local_domain_weights,
            "local_frame_domain_weights": local_frame_domain_weights,
            "local_sample_domain_weights": local_sample_domain_weights,
            "acoustic_sequence": acoustic_sequence,
            "aligned_ssl": aligned_ssl,
            "acoustic_ssl_gate": acoustic_ssl_gate,
            "model_sequence": model_sequence,
            "backend_input": backend_input,
            "acoustic_frequency_weights": acoustic_frequency_weights,
        }


def move_batch(batch: Dict[str, object], device: torch.device) -> Dict[str, object]:
    return {
        "waveform": batch["waveform"].to(device, non_blocking=True),
        "wave_lengths": batch["wave_lengths"].to(device, non_blocking=True),
        "ssl": (
            None
            if batch["ssl"] is None
            else batch["ssl"].to(device, non_blocking=True)
        ),
        "ssl_lengths": (
            None
            if batch["ssl_lengths"] is None
            else batch["ssl_lengths"].to(device, non_blocking=True)
        ),
        "target": batch["target"].to(device, non_blocking=True),
        "paths": batch["paths"],
    }


def regression_metrics(targets: Sequence[float], predictions: Sequence[float]) -> Dict[str, float]:
    y = np.asarray(targets, dtype=np.float64)
    p = np.asarray(predictions, dtype=np.float64)
    if y.size < 2:
        lcc = srcc = float("nan")
    else:
        lcc = float(pearsonr(y, p).statistic)
        srcc = float(spearmanr(y, p).statistic)
    return {
        "mse": float(np.mean((p - y) ** 2)),
        "lcc": lcc,
        "srcc": srcc,
    }


def require_finite_tensor(
    tensor: torch.Tensor,
    name: str,
    paths: Sequence[str],
) -> None:
    """Fail at the first invalid batch instead of poisoning all later epochs."""
    if bool(torch.isfinite(tensor).all().item()):
        return
    finite_mask = torch.isfinite(tensor)
    invalid_count = int((~finite_mask).sum().item())
    raise FloatingPointError(
        f"{name} contains {invalid_count} NaN/Inf values; "
        f"shape={tuple(tensor.shape)} paths={list(paths)[:4]}"
    )


def first_nonfinite_gradient(
    model: nn.Module,
) -> Optional[Tuple[str, int]]:
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        finite_mask = torch.isfinite(parameter.grad)
        if not bool(finite_mask.all().item()):
            return name, int((~finite_mask).sum().item())
    return None


def first_nonfinite_parameter(
    model: nn.Module,
) -> Optional[Tuple[str, int]]:
    for name, parameter in model.named_parameters():
        finite_mask = torch.isfinite(parameter)
        if not bool(finite_mask.all().item()):
            return name, int((~finite_mask).sum().item())
    return None


def build_optimizer(
    model: GSINet,
    learning_rate: float,
    weight_decay: float,
    gabor_parameter_lr_scale: float,
) -> torch.optim.Optimizer:
    """
    Use a smaller LR only for analytic Gabor shape/rate parameters.

    Learned convolutions and the temporal backend keep the base LR. This avoids
    one unstable filter update moving centre frequencies, widths, and
    modulation rates simultaneously by too much.
    """
    slow_parameter_tokens = (
        "erb_increment_logits",
        "sigma_logits",
        "temporal_rate_logits",
        "spectral_rate_raw",
        "sigma_t_logits",
        "sigma_f_logits",
    )
    regular_parameters: List[nn.Parameter] = []
    slow_gabor_parameters: List[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if any(token in name for token in slow_parameter_tokens):
            slow_gabor_parameters.append(parameter)
        else:
            regular_parameters.append(parameter)

    parameter_groups: List[Dict[str, object]] = [
        {
            "params": regular_parameters,
            "lr": learning_rate,
            "weight_decay": weight_decay,
        }
    ]
    if slow_gabor_parameters:
        parameter_groups.append(
            {
                "params": slow_gabor_parameters,
                "lr": learning_rate * gabor_parameter_lr_scale,
                "weight_decay": 0.0,
            }
        )
        print(
            "gabor_parameter_lr="
            f"{learning_rate * gabor_parameter_lr_scale:.3e} "
            f"({len(slow_gabor_parameters)} tensors)"
        )
    return torch.optim.AdamW(parameter_groups)


def make_loader(
    rows: Sequence[str],
    ssl_dir: Optional[str],
    config: ModelConfig,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    ssl_retries: int,
    ssl_retry_delay: float,
) -> DataLoader:
    dataset = STOIDataset(
        rows,
        ssl_dir=ssl_dir,
        sample_rate=config.sample_rate,
        ssl_retries=ssl_retries,
        ssl_retry_delay=ssl_retry_delay,
    )
    kwargs = dict(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_batch,
        persistent_workers=num_workers > 0,
    )
    if num_workers > 0:
        kwargs["prefetch_factor"] = 2
    return DataLoader(**kwargs)


@torch.no_grad()
def evaluate(
    model: GSINet,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    return_rows: bool = False,
) -> Tuple[Dict[str, float], List[Dict[str, object]]]:
    model.eval()
    targets: List[float] = []
    predictions: List[float] = []
    output_rows: List[Dict[str, object]] = []
    for raw_batch in tqdm(loader, desc="Evaluate", leave=False):
        batch = move_batch(raw_batch, device)
        require_finite_tensor(batch["waveform"], "evaluation waveform", batch["paths"])
        require_finite_tensor(batch["target"], "evaluation target", batch["paths"])
        if batch["ssl"] is not None:
            require_finite_tensor(
                batch["ssl"], "evaluation SSL feature", batch["paths"]
            )
        with autocast(enabled=use_amp):
            prediction = model(
                batch["waveform"],
                batch["wave_lengths"],
                ssl=batch["ssl"],
                ssl_lengths=batch["ssl_lengths"],
            )
        require_finite_tensor(
            prediction, "evaluation prediction", batch["paths"]
        )
        prediction_values = prediction.float().cpu().tolist()
        target_values = batch["target"].float().cpu().tolist()
        targets.extend(target_values)
        predictions.extend(prediction_values)
        if return_rows:
            output_rows.extend(
                {
                    "wav_path": path,
                    "target_stoi_0_100": 100.0 * target,
                    "predicted_stoi_0_100": 100.0 * pred,
                }
                for path, target, pred in zip(
                    batch["paths"], target_values, prediction_values
                )
            )
    return regression_metrics(targets, predictions), output_rows


def save_checkpoint(
    path: str,
    model: GSINet,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    epoch: int,
    best_score: float,
    metrics: Dict[str, float],
) -> None:
    invalid_parameter = first_nonfinite_parameter(model)
    if invalid_parameter is not None:
        raise FloatingPointError(
            "Refusing to save a checkpoint with non-finite parameters: "
            f"{invalid_parameter[0]} has {invalid_parameter[1]} invalid values."
        )
    if not math.isfinite(float(metrics.get("mse", float("nan")))):
        raise FloatingPointError(
            "Refusing to save a checkpoint with non-finite validation MSE."
        )
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(
        {
            "model_config": asdict(model.config),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "epoch": epoch,
            "best_score": best_score,
            "metrics": metrics,
        },
        path,
    )


def train(args: argparse.Namespace, config: ModelConfig) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    train_rows = read_list(args.train_list)
    val_rows = read_list(args.val_list)
    train_loader = make_loader(
        train_rows,
        args.ssl_dir,
        config,
        args.batch_size,
        True,
        args.num_workers,
        args.ssl_load_retries,
        args.ssl_retry_delay,
    )
    val_loader = make_loader(
        val_rows,
        args.ssl_dir,
        config,
        args.batch_size,
        False,
        args.num_workers,
        args.ssl_load_retries,
        args.ssl_retry_delay,
    )

    torch.autograd.set_detect_anomaly(bool(args.detect_anomaly))
    model = GSINet(config).to(device)
    optimizer = build_optimizer(
        model,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        gabor_parameter_lr_scale=args.gabor_parameter_lr_scale,
    )
    scaler = GradScaler(enabled=use_amp)
    start_epoch = 0
    best_score = -float("inf")

    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device)
        saved_config = model_config_from_dict(checkpoint["model_config"])
        if saved_config != config:
            raise ValueError(
                "Resume checkpoint config differs from current CLI config.\n"
                f"checkpoint={saved_config}\ncurrent={config}"
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_score = float(checkpoint.get("best_score", best_score))

    global_step = 0
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_loss = 0.0
        item_count = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for raw_batch in progress:
            batch = move_batch(raw_batch, device)
            require_finite_tensor(
                batch["waveform"], "training waveform", batch["paths"]
            )
            require_finite_tensor(
                batch["target"], "training target", batch["paths"]
            )
            if batch["ssl"] is not None:
                require_finite_tensor(
                    batch["ssl"], "training SSL feature", batch["paths"]
                )
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=use_amp):
                prediction = model(
                    batch["waveform"],
                    batch["wave_lengths"],
                    ssl=batch["ssl"],
                    ssl_lengths=batch["ssl_lengths"],
                )
                # Only utterance-level STOI supervision.
                loss = F.mse_loss(prediction, batch["target"])
            require_finite_tensor(
                prediction, "training prediction", batch["paths"]
            )
            require_finite_tensor(loss, "training loss", batch["paths"])

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if args.grad_clip > 0:
                grad_norm = nn.utils.clip_grad_norm_(
                    model.parameters(), args.grad_clip
                )
            else:
                grad_norm = nn.utils.clip_grad_norm_(
                    model.parameters(), float("inf")
                )
            if not bool(torch.isfinite(grad_norm).item()):
                invalid_gradient = first_nonfinite_gradient(model)
                if invalid_gradient is None:
                    gradient_message = "no individual invalid gradient found"
                else:
                    gradient_message = (
                        f"first_invalid_gradient={invalid_gradient[0]} "
                        f"invalid_values={invalid_gradient[1]}"
                    )
                raise FloatingPointError(
                    "Non-finite gradient norm before optimizer.step; "
                    f"epoch={epoch + 1} step={global_step + 1} "
                    f"{gradient_message} paths={list(batch['paths'])[:4]}"
                )

            scaler.step(optimizer)
            scaler.update()
            global_step += 1

            should_check_parameters = (
                global_step <= args.initial_parameter_check_steps
                or (
                    args.parameter_check_interval > 0
                    and global_step % args.parameter_check_interval == 0
                )
            )
            if should_check_parameters:
                invalid_parameter = first_nonfinite_parameter(model)
                if invalid_parameter is not None:
                    raise FloatingPointError(
                        "optimizer.step produced a non-finite parameter; "
                        f"epoch={epoch + 1} step={global_step} "
                        f"parameter={invalid_parameter[0]} "
                        f"invalid_values={invalid_parameter[1]} "
                        f"paths={list(batch['paths'])[:4]}"
                    )

            batch_size = batch["target"].size(0)
            epoch_loss += float(loss.detach()) * batch_size
            item_count += batch_size
            progress.set_postfix(loss=f"{epoch_loss / item_count:.6f}")

        val_metrics, _ = evaluate(model, val_loader, device, use_amp)
        if not math.isfinite(val_metrics["mse"]):
            raise FloatingPointError(
                f"Validation MSE is non-finite at epoch {epoch + 1}."
            )
        finite_correlations = [
            value
            for value in (val_metrics["lcc"], val_metrics["srcc"])
            if math.isfinite(value)
        ]
        if finite_correlations:
            val_score = float(np.mean(finite_correlations))
        else:
            # Constant finite predictions can make both correlations
            # undefined early in training. Save the first finite checkpoint as
            # a recoverable fallback; any defined correlation will supersede it.
            val_score = -1.0
            print(
                "warning: validation correlations are undefined; "
                "using selection_score=-1.0 for this finite checkpoint"
            )
        print(
            f"epoch={epoch + 1} train_mse={epoch_loss / max(item_count, 1):.6f} "
            f"val_mse={val_metrics['mse']:.6f} "
            f"val_lcc={val_metrics['lcc']:.4f} "
            f"val_srcc={val_metrics['srcc']:.4f} "
            f"selection_score={val_score:.4f}"
        )

        save_checkpoint(
            args.last_checkpoint,
            model,
            optimizer,
            scaler,
            epoch,
            max(best_score, val_score),
            val_metrics,
        )
        if val_score > best_score:
            best_score = float(val_score)
            save_checkpoint(
                args.best_checkpoint,
                model,
                optimizer,
                scaler,
                epoch,
                best_score,
                val_metrics,
            )
            print(f"saved best checkpoint: {args.best_checkpoint}")


def load_model_from_checkpoint(
    checkpoint_path: str, device: torch.device
) -> Tuple[GSINet, Dict[str, object]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = model_config_from_dict(checkpoint["model_config"])
    model = GSINet(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, checkpoint


def test(args: argparse.Namespace) -> None:
    if args.checkpoint is None:
        raise ValueError("--checkpoint is required in test mode.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    model, checkpoint = load_model_from_checkpoint(args.checkpoint, device)
    config = model.config
    print(f"checkpoint_model_config={asdict(config)}")

    if config.use_ssl != (args.ssl_dir is not None):
        raise ValueError(
            f"Checkpoint use_ssl={config.use_ssl}, but --ssl_dir supplied="
            f"{args.ssl_dir is not None}."
        )
    rows = read_list(args.test_list)
    if args.test_limit > 0 and args.test_limit < len(rows):
        rng = random.Random(args.seed)
        rows = rng.sample(rows, args.test_limit)
    loader = make_loader(
        rows,
        args.ssl_dir,
        config,
        args.batch_size,
        False,
        args.num_workers,
        args.ssl_load_retries,
        args.ssl_retry_delay,
    )
    metrics, output_rows = evaluate(
        model, loader, device, use_amp, return_rows=True
    )
    print(
        f"test_n={len(output_rows)} mse={metrics['mse']:.6f} "
        f"lcc={metrics['lcc']:.4f} srcc={metrics['srcc']:.4f}"
    )

    os.makedirs(os.path.dirname(args.prediction_csv) or ".", exist_ok=True)
    with open(args.prediction_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "wav_path",
                "target_stoi_0_100",
                "predicted_stoi_0_100",
            ],
        )
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"saved predictions: {args.prediction_csv}")
    if "metrics" in checkpoint:
        print(f"checkpoint validation metrics: {checkpoint['metrics']}")


def smoke_test(config: ModelConfig) -> None:
    """
    Two real optimization steps followed by a third finite forward check.

    Stable-v1 only called backward once and therefore missed the observed
    failure mode: parameters became NaN at the first optimizer.step and the
    second batch failed.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GSINet(config).to(device)
    model.train()
    optimizer = build_optimizer(
        model,
        learning_rate=5.0e-5,
        weight_decay=1.0e-4,
        gabor_parameter_lr_scale=0.10,
    )
    target = torch.tensor([0.35, 0.80], device=device)
    losses: List[float] = []
    details = None

    for step in range(2):
        waveform = torch.randn(2, 16000, device=device)
        if step == 1:
            # Explicitly exercise a silent example, where the old sqrt(0)
            # backward singularity was most likely to occur.
            waveform[1].zero_()
        wave_lengths = torch.tensor([16000, 13721], device=device)
        ssl = ssl_lengths = None
        if config.use_ssl:
            ssl = torch.randn(2, 51, config.ssl_dim, device=device)
            ssl_lengths = torch.tensor([51, 43], device=device)

        optimizer.zero_grad(set_to_none=True)
        details = model(
            waveform,
            wave_lengths,
            ssl=ssl,
            ssl_lengths=ssl_lengths,
            return_details=True,
        )
        loss = F.mse_loss(details["stoi"], target)
        require_finite_tensor(
            details["stoi"], f"smoke prediction step {step + 1}", ["synthetic"]
        )
        require_finite_tensor(
            loss, f"smoke loss step {step + 1}", ["synthetic"]
        )
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not bool(torch.isfinite(grad_norm).item()):
            invalid_gradient = first_nonfinite_gradient(model)
            raise FloatingPointError(
                f"smoke step {step + 1} produced non-finite gradients: "
                f"{invalid_gradient}"
            )
        optimizer.step()
        invalid_parameter = first_nonfinite_parameter(model)
        if invalid_parameter is not None:
            raise FloatingPointError(
                f"smoke optimizer step {step + 1} produced invalid parameter "
                f"{invalid_parameter}"
            )
        losses.append(float(loss.detach()))

    # A third forward verifies that the second optimizer update also left a
    # usable model.
    with torch.no_grad():
        final_prediction = model(
            waveform,
            wave_lengths,
            ssl=ssl,
            ssl_lengths=ssl_lengths,
        )
    require_finite_tensor(
        final_prediction, "post-update smoke prediction", ["synthetic"]
    )

    assert details["stoi"].shape == (2,)
    assert details["frame_scores"].shape == details["attention_weights"].shape
    expected_sequence_dims = {
        "acoustic_sequence": config.acoustic_dim,
        "aligned_ssl": config.ssl_projected_dim,
        "model_sequence": config.acoustic_dim,
        "backend_input": config.conformer_dim,
    }
    reference_time = details["frame_scores"].size(1)
    for key, expected_dim in expected_sequence_dims.items():
        sequence = details[key]
        if sequence is not None:
            assert sequence.size(1) == reference_time
            assert sequence.size(-1) == expected_dim
    if config.feature_type in {"combined", "full"}:
        assert details["aligned_stft_map"].shape[2:] == details["gabor_map"].shape[2:]
        assert details["local_domain_weights"].shape[1] == 2
    if config.feature_type == "full":
        assert details["acoustic_ssl_gate"].shape == (
            2, reference_time, 1
        )
    print(
        "smoke_test_ok "
        f"feature_type={config.feature_type} "
        f"temporal_model={config.temporal_model} "
        f"pooling={config.pooling} "
        f"stoi_shape={tuple(details['stoi'].shape)} "
        f"sequence_shape={tuple(details['frame_scores'].shape)} "
        f"model_dim={details['model_sequence'].size(-1)} "
        f"step_losses={[round(value, 6) for value in losses]} "
        f"post_update_prediction="
        f"{[round(value, 6) for value in final_prediction.cpu().tolist()]}"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "GSI-Net local 2-D STFT-Gabor fusion with balanced 512-D "
            "acoustic/SSL branches and protected SSL residual fusion"
        )
    )
    parser.add_argument("--mode", choices=["train", "test", "smoke"], default="train")
    parser.add_argument("--gpus", default="0")
    parser.add_argument(
        "--train_list",
        default="/gemini/data-1/config/train_list_15895.txt",
    )
    parser.add_argument(
        "--val_list",
        default="/gemini/data-1/config/val_list_15895.txt",
    )
    parser.add_argument(
        "--test_list",
        default="/gemini/data-1/config/audio_test_estoi_100.txt",
    )
    parser.add_argument(
        "--ssl_dir",
        default=None,
        help=(
            "Directory of pre-extracted [T,D] .npy files. Required by "
            "--feature_type ssl and full; forbidden for acoustic-only modes."
        ),
    )
    parser.add_argument(
        "--feature_type",
        choices=FEATURE_TYPES,
        default="full",
        help=(
            "Input representation: stft, gabor, combined (STFT+Gabor), "
            "ssl, or full (STFT+Gabor+SSL). In test mode the checkpoint "
            "configuration is authoritative."
        ),
    )
    parser.add_argument("--ssl_dim", type=int, default=768)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--learning_rate", type=float, default=5.0e-5)
    parser.add_argument("--weight_decay", type=float, default=1.0e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument(
        "--gabor_parameter_lr_scale",
        type=float,
        default=0.10,
        help=(
            "LR multiplier for learnable Gabor centre/width/modulation-rate "
            "parameters. Other parameters use --learning_rate."
        ),
    )
    parser.add_argument(
        "--detect_anomaly",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable slow autograd traceback diagnostics for a short debug run.",
    )
    parser.add_argument(
        "--initial_parameter_check_steps",
        type=int,
        default=5,
        help="Check every model parameter after each of the first N updates.",
    )
    parser.add_argument(
        "--parameter_check_interval",
        type=int,
        default=500,
        help="Check all model parameters every N updates; 0 disables periodic checks.",
    )
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--ssl_load_retries", type=int, default=5)
    parser.add_argument("--ssl_retry_delay", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--gabor_filters", type=int, default=64)
    parser.add_argument("--branch_hidden", type=int, default=32)
    parser.add_argument(
        "--fusion_channels",
        type=int,
        default=64,
        help="Channels in the locally fused 2-D acoustic map.",
    )
    parser.add_argument(
        "--tf_map_dim",
        type=int,
        default=64,
        help="2-D encoder width before frequency aggregation.",
    )
    parser.add_argument(
        "--acoustic_dim",
        type=int,
        default=DEFAULT_ACOUSTIC_FEATURE_DIM,
        help="Fused acoustic sequence dimension; use 512.",
    )
    parser.add_argument(
        "--ssl_projected_dim",
        type=int,
        default=DEFAULT_SSL_FEATURE_DIM,
        help="Projected SSL sequence dimension; use 512.",
    )
    parser.add_argument("--conformer_dim", type=int, default=512)
    parser.add_argument("--conformer_layers", type=int, default=4)
    parser.add_argument("--conformer_heads", type=int, default=8)
    parser.add_argument("--conformer_conv_kernel", type=int, default=31)
    parser.add_argument("--bilstm_layers", type=int, default=2)
    parser.add_argument(
        "--temporal_model",
        choices=["none", "conformer", "bilstm"],
        default="conformer",
        help="Temporal backend used by the architecture ablation.",
    )
    parser.add_argument(
        "--pooling",
        choices=["mean", "attention"],
        default="attention",
        help="Utterance-level pooling used by the architecture ablation.",
    )
    parser.add_argument("--dropout", type=float, default=0.10)

    parser.add_argument(
        "--best_checkpoint",
        default=None,
    )
    parser.add_argument(
        "--last_checkpoint",
        default=None,
    )
    parser.add_argument("--resume", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--prediction_csv",
        default="/gemini/output/GSI-Net_local2d_512_predictions.csv",
    )
    parser.add_argument(
        "--test_limit",
        type=int,
        default=0,
        help="0 evaluates the complete test list; positive values sample deterministically.",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.fusion_channels <= 0 or args.tf_map_dim <= 0:
        raise ValueError("fusion_channels and tf_map_dim must be positive.")
    if args.acoustic_dim != 512:
        raise ValueError(
            "This controlled design requires --acoustic_dim 512."
        )
    if args.ssl_projected_dim <= 0:
        raise ValueError("ssl_projected_dim must be positive.")
    if args.ssl_projected_dim != args.acoustic_dim:
        raise ValueError(
            "Balanced fusion requires ssl_projected_dim == acoustic_dim (512)."
        )
    if (
        args.temporal_model == "conformer"
        and args.conformer_dim % args.conformer_heads != 0
    ):
        raise ValueError("conformer_dim must be divisible by conformer_heads.")
    if args.conformer_conv_kernel % 2 == 0:
        raise ValueError("conformer_conv_kernel must be odd.")
    if args.ssl_dim <= 0:
        raise ValueError("ssl_dim must be positive.")
    if args.bilstm_layers <= 0:
        raise ValueError("bilstm_layers must be positive.")
    if not 0.0 < args.gabor_parameter_lr_scale <= 1.0:
        raise ValueError(
            "gabor_parameter_lr_scale must be in the interval (0,1]."
        )
    if args.initial_parameter_check_steps < 0:
        raise ValueError("initial_parameter_check_steps must be non-negative.")
    if args.parameter_check_interval < 0:
        raise ValueError("parameter_check_interval must be non-negative.")
    if args.mode == "train":
        needs_ssl = args.feature_type in SSL_FEATURE_TYPES
        if needs_ssl and args.ssl_dir is None:
            raise ValueError(
                f"--feature_type {args.feature_type} requires --ssl_dir."
            )
        if not needs_ssl and args.ssl_dir is not None:
            raise ValueError(
                f"--feature_type {args.feature_type} does not use SSL; "
                "remove --ssl_dir."
            )
        if not os.path.isfile(args.train_list):
            raise FileNotFoundError(args.train_list)
        if not os.path.isfile(args.val_list):
            raise FileNotFoundError(args.val_list)
    if args.mode == "test" and not os.path.isfile(args.test_list):
        raise FileNotFoundError(args.test_list)
    if args.ssl_dir is not None and not os.path.isdir(args.ssl_dir):
        raise NotADirectoryError(args.ssl_dir)


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    seed_everything(args.seed)
    validate_args(args)

    config = ModelConfig(
        ssl_dim=args.ssl_dim,
        gabor_filters=args.gabor_filters,
        branch_hidden=args.branch_hidden,
        fusion_channels=args.fusion_channels,
        tf_map_dim=args.tf_map_dim,
        acoustic_dim=args.acoustic_dim,
        ssl_projected_dim=args.ssl_projected_dim,
        conformer_dim=args.conformer_dim,
        conformer_layers=args.conformer_layers,
        conformer_heads=args.conformer_heads,
        conformer_conv_kernel=args.conformer_conv_kernel,
        bilstm_layers=args.bilstm_layers,
        temporal_model=args.temporal_model,
        pooling=args.pooling,
        dropout=args.dropout,
        use_ssl=args.feature_type in SSL_FEATURE_TYPES,
        feature_type=args.feature_type,
    )
    model_tag = {
        "stft": "stft_only",
        "gabor": "gabor_only",
        "combined": "acoustic_only",
        "ssl": "ssl_only",
        "full": "full_ssl",
    }[config.feature_type]
    if args.best_checkpoint is None:
        args.best_checkpoint = (
            f"/gemini/output/checkpoints/"
            f"GSI-Net_local2d_512_stable_v2_{model_tag}_"
            f"{config.temporal_model}_{config.pooling}_best.pt"
        )
    if args.last_checkpoint is None:
        args.last_checkpoint = (
            f"/gemini/output/checkpoints/"
            f"GSI-Net_local2d_512_stable_v2_{model_tag}_"
            f"{config.temporal_model}_{config.pooling}_last.pt"
        )
    if args.mode == "train":
        print(f"model_config={asdict(config)}")
        train(args, config)
    elif args.mode == "test":
        test(args)
    else:
        print(f"model_config={asdict(config)}")
        smoke_test(config)


if __name__ == "__main__":
    main()
