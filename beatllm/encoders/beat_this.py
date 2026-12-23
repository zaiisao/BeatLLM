"""Frozen Beat This! feature extraction using the official upstream package."""
from __future__ import annotations

from pathlib import Path
import sys

import torch

from .base import FeatureStream, MusicalFeatures


def load_beat_this(checkpoint: str | Path, source_root: str | Path,
                   device: str | torch.device = "cpu"):
    root = Path(source_root).resolve()
    if not (root / "beat_this" / "model" / "beat_tracker.py").is_file():
        raise FileNotFoundError(f"Beat This! source not found under {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from beat_this.inference import load_model
    model = load_model(str(checkpoint), device=device).eval()
    model.requires_grad_(False)
    return model


class BeatThisFeatureEncoder:
    """Expose final contextual states and continuous native head logits.

    The official preprocessing emits one model position per 20 ms. Centered
    STFT may produce a final position at exactly the segment endpoint; this
    wrapper retains only positions strictly inside `[0,duration)` so every
    timestamp has physical meaning and satisfies BeatLLM's anchor contract.
    """

    frame_rate_hz = 50.0

    def __init__(self, model, spectrogram_transform=None):
        self.model = model.eval()
        self.model.requires_grad_(False)
        if spectrogram_transform is None:
            from beat_this.preprocessing import LogMelSpect
            spectrogram_transform = LogMelSpect(device=next(model.parameters()).device)
        self.spectrogram_transform = spectrogram_transform

    @torch.inference_mode()
    def from_spectrogram(self, spectrogram: torch.Tensor, duration_s: float,
                         excerpt_start_s: float = 0.0,
                         recording_id: str | None = None) -> MusicalFeatures:
        if spectrogram.ndim != 2:
            raise ValueError("spectrogram must have native [T,128] layout")
        target_frames = round(duration_s * self.frame_rate_hz)
        if abs(duration_s * self.frame_rate_hz - target_frames) > 1e-6:
            raise ValueError("duration must map to an integer number of native 50-Hz frames")
        device = next(self.model.parameters()).device
        from beat_this.inference import zeropad
        # This is the same six-frame native boundary pad used by
        # split_predict_aggregate for pieces shorter than its 1500-frame chunk.
        padded = zeropad(spectrogram.to(device=device, dtype=torch.float32), left=6, right=6)
        x = padded.unsqueeze(0)
        hidden = self.model.transformer_blocks(self.model.frontend(x))
        heads = self.model.task_heads(hidden)
        available = hidden.shape[1] - 12
        if available < target_frames:
            raise ValueError(f"encoder emitted {available} unpadded frames; {target_frames} required")
        hidden = hidden[:, 6:6 + target_frames].float()
        logits = torch.stack((heads["beat"][:, 6:6 + target_frames],
                              heads["downbeat"][:, 6:6 + target_frames]), dim=-1).float()
        times = torch.arange(target_frames, device=device, dtype=torch.float32) / self.frame_rate_hz
        streams = {
            "beat_this_hidden": FeatureStream(hidden, times, name="beat_this_hidden"),
            "beat_this_logits": FeatureStream(logits, times, name="beat_this_logits"),
        }
        result = MusicalFeatures(
            streams, self.frame_rate_hz, duration_s, excerpt_start_s,
            encoder="Beat This!", metadata={"recording_id": recording_id,
            "native_frame_rate_hz": self.frame_rate_hz,
            "native_temporal_mapping": "index / 50 seconds; endpoint frame excluded",
            "native_boundary_policy": "six zero spectrogram frames added before and after the input crop",
            "input_spectrogram_frames": int(spectrogram.shape[0]),
            "encoder_output_frames": int(available),
        })
        result.validate()
        return result

    @torch.inference_mode()
    def from_audio(self, waveform: torch.Tensor, sample_rate: int,
                   duration_s: float | None = None, **kwargs) -> MusicalFeatures:
        if waveform.ndim != 1:
            raise ValueError("waveform must be mono; use the upstream preprocessing for channel mix")
        device = next(self.model.parameters()).device
        if sample_rate != 22050:
            import soxr
            samples = soxr.resample(waveform.detach().cpu().numpy(), sample_rate, 22050)
            waveform = torch.as_tensor(samples, device=device, dtype=torch.float32)
        else:
            waveform = waveform.to(device=device, dtype=torch.float32)
        actual_duration = waveform.numel() / 22050
        if duration_s is None:
            duration_s = round(actual_duration * self.frame_rate_hz) / self.frame_rate_hz
        spectrogram = self.spectrogram_transform(waveform)
        return self.from_spectrogram(spectrogram, duration_s, **kwargs)
