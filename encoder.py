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


def load_audio(path, sr=SAMPLE_RATE):
    """Read a wav (RIFF or NIST sphere), mix to mono, resample to `sr`."""
    wav, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if file_sr != sr:
        g = gcd(int(file_sr), sr)
        wav = resample_poly(wav, sr // g, int(file_sr) // g).astype(np.float32)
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
        self.device =  torch.device("cpu") #device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.extractor = _load_feature_extractor(model_name)
        self.model = _load_model(model_name).to(self.device).eval()

    @torch.no_grad()
    def encode(self, wav):
        """wav: 1-D float array at 16 kHz -> (n_layers + 1, n_frames, dim).

        Index 0 is the pre-transformer embedding; 1..N are transformer layers.
        Utterances are encoded one at a time (no padding artefacts).
        """
        inputs = self.extractor(wav, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        out = self.model(inputs.input_values.to(self.device), output_hidden_states=True)
        hidden = torch.stack(out.hidden_states, dim=0)[:, 0]   # drop batch dim
        return hidden.cpu().numpy()
