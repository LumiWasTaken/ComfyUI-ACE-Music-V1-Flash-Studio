"""CPU unit tests verifying ComfyUI AUDIO <-> LATENT ([B, 128, T_25hz], type='audio') and AUDIO -> AUDIO nodes."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
TEST_MODELS_DIR = Path(os.environ["ACE_TEST_MODELS_DIR"]) if os.environ.get("ACE_TEST_MODELS_DIR") else None
TEST_DECODER_DIR = Path(os.environ["ACE_TEST_DECODER_DIR"]) if os.environ.get("ACE_TEST_DECODER_DIR") else None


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


def test_node_mappings_and_real_weights(tmp_path: Path) -> None:
    pkg = _load_pkg()
    assert set(pkg.NODE_CLASS_MAPPINGS.keys()) == {
        "AceFlashSpecEncoderLoader",
        "AceFlashSpecEncodeAudio",
        "AceFlashSpecDecoderLoader",
        "AceFlashSpecDecodeAudio",
        "AceFlashSpecRefinerLoader",
        "AceFlashSpecRefineAudio",
    }

    # Verify INPUT_TYPES never fail or mutate directories when registered
    for node_cls in pkg.NODE_CLASS_MAPPINGS.values():
        inp = node_cls.INPUT_TYPES()
        assert "required" in inp

    if TEST_MODELS_DIR is None:
        return
    enc_ckpt = TEST_MODELS_DIR / "spec_encoder_4096.safetensors"
    ref_ckpt = TEST_MODELS_DIR / "spec_refiner_4096.safetensors"
    if not (enc_ckpt.is_file() and ref_ckpt.is_file()):
        return

    # Refiner without refiner_config.json must raise FileNotFoundError instead of silently using defaults
    orphan_sf = tmp_path / "spec_refiner_4096.safetensors"
    orphan_sf.symlink_to(ref_ckpt)
    ref_loader = pkg.NODE_CLASS_MAPPINGS["AceFlashSpecRefinerLoader"]()
    with pytest.raises(FileNotFoundError):
        ref_loader.load_refiner(str(orphan_sf), device="cpu")

    # 1. SpecEncoder-4096 Loader & Audio -> Latent (`type == "audio"`, unified peak protection)
    enc_loader = pkg.NODE_CLASS_MAPPINGS["AceFlashSpecEncoderLoader"]()
    (encoder,) = enc_loader.load_encoder(str(enc_ckpt), device="cpu")
    enc_node = pkg.NODE_CLASS_MAPPINGS["AceFlashSpecEncodeAudio"]()
    audio_in = {"waveform": torch.randn(1, 1, 44100 * 2) * 1.5, "sample_rate": 44100}
    (latent_dict,) = enc_node.encode(encoder, audio_in, window_frames=64, stride_frames=48)
    assert latent_dict.get("type") == "audio"
    z = latent_dict["samples"]
    assert z.ndim == 3 and z.shape == (1, 128, 50)
    assert torch.isfinite(z).all()

    # 2. Optional SpecDecoder-4096 closed-loop z1 correction + Latent -> Audio decode
    if TEST_DECODER_DIR is not None and (TEST_DECODER_DIR / "weights.safetensors").is_file():
        dec_loader = pkg.NODE_CLASS_MAPPINGS["AceFlashSpecDecoderLoader"]()
        (decoder,) = dec_loader.load_decoder(str(TEST_DECODER_DIR), device="cpu")
        (latent_z1,) = enc_node.encode(encoder, audio_in, window_frames=64, stride_frames=48, decoder=decoder)
        assert latent_z1["samples"].shape == (1, 128, 50)
        assert not torch.allclose(latent_z1["samples"], z)

        dec_node = pkg.NODE_CLASS_MAPPINGS["AceFlashSpecDecodeAudio"]()
        (decoded_audio,) = dec_node.decode(decoder, latent_z1)
        assert decoded_audio["sample_rate"] == 48000
        assert decoded_audio["waveform"].shape == (1, 2, 50 * 1920)
        assert torch.isfinite(decoded_audio["waveform"]).all()

    # 3. SpecRefiner-4096 Loader & Audio -> Audio (48 kHz stereo)
    (refiner,) = ref_loader.load_refiner(str(ref_ckpt), device="cpu")
    ref_node = pkg.NODE_CLASS_MAPPINGS["AceFlashSpecRefineAudio"]()
    audio_48k = {"waveform": torch.randn(1, 2, 48000 * 2) * 0.25, "sample_rate": 48000}
    (audio_out,) = ref_node.refine(refiner, audio_48k, chunk_stft_frames=512, use_cpu_pocketfft=True)
    assert audio_out["sample_rate"] == 48000
    assert audio_out["waveform"].shape == (1, 2, 96000)
    assert torch.isfinite(audio_out["waveform"]).all()
