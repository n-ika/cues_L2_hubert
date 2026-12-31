"""Step 1: encode audio through HuBERT and keep every layer's hidden states."""
from math import gcd

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import HubertModel, Wav2Vec2FeatureExtractor

from config import DO_NORMALIZE_FALLBACK, MODEL_NAME, SAMPLE_RATE

# HuBERT's CNN front end: 20 ms stride (320 samples), 400-sample receptive field.
CONV_STRIDE = 320
CONV_RECEPTIVE_FIELD = 400


def load_audio(path, sr=SAMPLE_RATE, start_s=None, end_s=None):
    """Read a wav / flac / NIST sphere file, mix to mono, resample to `sr`.

    start_s / end_s (seconds, in the file's own timeline) read only that slice.
    Used for corpora distributed as long recordings (Seoul: 10-minute flac
    files) where tokens are defined per utterance. The returned waveform starts
    at start_s, so token times must be expressed relative to start_s.
    """
    info = sf.info(str(path))
    file_sr = int(info.samplerate)
    first = 0 if start_s is None else max(0, int(round(start_s * file_sr)))
    last = None if end_s is None else min(info.frames, int(round(end_s * file_sr)))
    wav, _ = sf.read(str(path), start=first, stop=last, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if file_sr != sr:
        g = gcd(file_sr, sr)
        wav = resample_poly(wav, sr // g, file_sr // g).astype(np.float32)
    return wav


def frame_centers(n_frames):
    """Centre time (s) of each HuBERT frame."""
    return (np.arange(n_frames) * CONV_STRIDE + CONV_RECEPTIVE_FIELD / 2) / SAMPLE_RATE


def _load_feature_extractor(model_name):
    try:
        return Wav2Vec2FeatureExtractor.from_pretrained(model_name)
    except Exception:
        # Some checkpoints ship without a preprocessor config.
        print(f"[encoder] no preprocessor config for {model_name}; "
              f"using do_normalize={DO_NORMALIZE_FALLBACK}")
        return Wav2Vec2FeatureExtractor(
            feature_size=1, sampling_rate=SAMPLE_RATE, padding_value=0.0,
            do_normalize=DO_NORMALIZE_FALLBACK, return_attention_mask=False,
        )


def _load_model(model_name):
    try:
        return HubertModel.from_pretrained(model_name)
    except OSError:
        # Checkpoint published with Flax weights only (needs `flax` installed).
        return HubertModel.from_pretrained(model_name, from_flax=True)


class HubertEncoder:
    def __init__(self, model_name=MODEL_NAME, device=None):
        self.model_name = model_name
        # GPU when available (was hard-coded to CPU); pass device="cpu" to force it.
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.extractor = _load_feature_extractor(model_name)
        self.model = _load_model(model_name).to(self.device).eval()

    @torch.no_grad()
    def encode(self, wav):
        """wav: 1-D float array at 16 kHz -> (n_layers + 1, n_frames, dim).

        Index 0 is the transformer input (projected CNN features + convolutional position
        embedding, layer-normalised); 1..N are the transformer layers' outputs.
        Utterances are encoded one at a time (no padding artefacts).
        """
        inputs = self.extractor(wav, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        out = self.model(inputs.input_values.to(self.device), output_hidden_states=True)
        hidden = torch.stack(out.hidden_states, dim=0)[:, 0]   # drop batch dim
        return hidden.float().cpu().numpy()
