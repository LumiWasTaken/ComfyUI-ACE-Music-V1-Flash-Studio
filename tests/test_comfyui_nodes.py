"""CPU unit tests verifying ComfyUI AUDIO -> LATENT ([B, 128, T_25hz]) and AUDIO -> AUDIO nodes."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

import os

PKG_ROOT = Path(__file__).resolve().parents[1]
TEST_MODELS_DIR = Path(os.environ["ACE_TEST_MODELS_DIR"]) if os.environ.get("ACE_TEST_MODELS_DIR") else None


def _load_pkg():
    spec = importlib.util.spec_from_file_location(
        "comfyui_ace_music_v1_flash_studio",
        PKG_ROOT / "__init__.py",
        submodule_search_locations=[str(PKG_ROOT)],
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_node_mappings_and_real_weights() -> None:
    pkg = _load_pkg()
    assert set(pkg.NODE_CLASS_MAPPINGS.keys()) == {
        "AceFlashSpecEncoderLoader",
        "AceFlashSpecEncodeAudio",
        "AceFlashSpecRefinerLoader",
        "AceFlashSpecRefineAudio",
    }

    if TEST_MODELS_DIR is None:
        return
    enc_ckpt = TEST_MODELS_DIR / "spec_encoder_4096.safetensors"
    ref_ckpt = TEST_MODELS_DIR / "spec_refiner_4096.safetensors"
    if not (enc_ckpt.is_file() and ref_ckpt.is_file()):
        return

    # 1. Test SpecEncoder-4096 Loader & Audio -> Latent (44.1 kHz mono input -> auto-resampled 48 kHz stereo -> [1, 128, 50])
    enc_loader = pkg.NODE_CLASS_MAPPINGS["AceFlashSpecEncoderLoader"]()
    (encoder,) = enc_loader.load_encoder(str(enc_ckpt), device="cpu")
    enc_node = pkg.NODE_CLASS_MAPPINGS["AceFlashSpecEncodeAudio"]()
    audio_in = {"waveform": torch.randn(1, 1, 44100 * 2) * 0.25, "sample_rate": 44100}
    (latent_dict,) = enc_node.encode(encoder, audio_in, window_frames=128, stride_frames=96)
    z = latent_dict["samples"]
    assert z.ndim == 3 and z.shape[0] == 1 and z.shape[1] == 128 and z.shape[2] == 50
    assert torch.isfinite(z).all()

    # 2. Test SpecRefiner-4096 Loader & Audio -> Audio (48 kHz stereo)
    ref_loader = pkg.NODE_CLASS_MAPPINGS["AceFlashSpecRefinerLoader"]()
    (refiner,) = ref_loader.load_refiner(str(ref_ckpt), device="cpu")
    ref_node = pkg.NODE_CLASS_MAPPINGS["AceFlashSpecRefineAudio"]()
    audio_48k = {"waveform": torch.randn(1, 2, 48000 * 2) * 0.25, "sample_rate": 48000}
    (audio_out,) = ref_node.refine(refiner, audio_48k, chunk_stft_frames=512, use_cpu_pocketfft=True)
    assert audio_out["sample_rate"] == 48000
    assert audio_out["waveform"].shape == (1, 2, 96000)
    assert torch.isfinite(audio_out["waveform"]).all()
