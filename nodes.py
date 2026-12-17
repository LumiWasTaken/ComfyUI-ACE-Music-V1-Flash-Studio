"""ComfyUI nodes for ACE-Music-V1-Flash-Studio:
  - AceFlashSpecEncoderLoader: Load `spec_encoder_4096.safetensors` + `spec_encoder_config.json`.
  - AceFlashSpecEncodeAudio:   Encode 48 kHz stereo ComfyUI AUDIO -> native Flash `[B, 128, T_25hz]` LATENT (optional closed-loop `decoder`).
  - AceFlashSpecDecoderLoader: Load upstream `ACE-Music/ACE-Music-V1-Flash` `decoder/` (`weights.safetensors` + `config.json`).
  - AceFlashSpecDecodeAudio:   Decode `[B, 128, T_25hz]` Flash LATENT -> 48 kHz stereo ComfyUI AUDIO.
  - AceFlashSpecRefinerLoader: Load `spec_refiner_4096.safetensors` + `refiner_config.json` (zero symlinks).
  - AceFlashSpecRefineAudio:   Apply `> 4.5 kHz` Mid/Side spectral filter (`< 4.5 kHz` STFT bins unmodified).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torchaudio

from .models.ace_spec_encoder_v2 import AceSpecEncoderV2
from .models.spec_decoder import AceFlashAudioDecoder
from .models.spec_refiner_universal import SpecRefinerUniversal4096

HF_DEFAULT_REPO = "Luni/ACE-Music-V1-Flash-Studio"
HF_UPSTREAM_REPO = "ACE-Music/ACE-Music-V1-Flash"
TARGET_SAMPLE_RATE = 48_000

try:
    import folder_paths  # type: ignore
except ImportError:
    folder_paths = None

try:
    import comfy.model_management as model_management  # type: ignore
except ImportError:
    model_management = None


def _get_acemusic_model_dirs() -> list[Path]:
    """Return candidate `models/acemusic` directories without mutating read-only filesystems."""
    dirs: list[Path] = []
    if folder_paths is not None:
        base = Path(folder_paths.models_dir) / "acemusic"
        if "acemusic" not in folder_paths.folder_names_and_paths:
            try:
                folder_paths.add_model_folder_path("acemusic", str(base))
            except Exception:
                pass
        for p in folder_paths.get_folder_paths("acemusic"):
            dirs.append(Path(p))
    if env_dir := os.environ.get("ACEMUSIC_STUDIO_MODELS_DIR", "").strip():
        dirs.append(Path(env_dir).expanduser())
    if env_models := os.environ.get("ACEMUSIC_MODELS_DIR", "").strip():
        dirs.append(Path(env_models).expanduser())
    dirs.append(Path.home() / ".local" / "share" / "acemusic" / "models" / "studio")
    dirs.append(Path.home() / ".cache" / "acemusic" / "models" / "studio")
    return dirs


def _list_local_safetensors(default_name: str, keyword: str) -> list[str]:
    found: list[str] = [f"hf://{HF_DEFAULT_REPO}/{default_name}"]
    seen = set(found)
    for d in _get_acemusic_model_dirs():
        if d.is_dir():
            for p in sorted(d.glob("*.safetensors")):
                if keyword in p.name.lower() and p.name not in seen:
                    found.append(p.name)
                    seen.add(p.name)
    return found


def _list_local_decoders() -> list[str]:
    default_hf = f"hf://{HF_UPSTREAM_REPO}/decoder/weights.safetensors"
    found: list[str] = [default_hf]
    seen = set(found)
    for d in _get_acemusic_model_dirs():
        for cand in (d / "decoder" / "weights.safetensors", d.parent / "decoder" / "weights.safetensors"):
            if cand.is_file():
                label = str(cand.parent)
                if label not in seen:
                    found.append(label)
                    seen.add(label)
    return found


def _resolve_exec_device(device_choice: str) -> torch.device:
    if device_choice == "cpu":
        return torch.device("cpu")
    if device_choice == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_management is not None:
        return model_management.get_torch_device()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _offload_device() -> torch.device:
    if model_management is not None:
        return model_management.unet_offload_device()
    return torch.device("cpu")


def _check_interrupt() -> None:
    if model_management is not None and hasattr(model_management, "throw_exception_if_processing_interrupted"):
        model_management.throw_exception_if_processing_interrupted()


def _prepare_model_vram(module: torch.nn.Module, target_dev: torch.device) -> None:
    if model_management is not None and target_dev.type != "cpu":
        param_bytes = sum(p.numel() * p.element_size() for p in module.parameters())
        model_management.free_memory(param_bytes + 512 * 1024 * 1024, target_dev)
    module.to(target_dev)
    if isinstance(module, AceSpecEncoderV2):
        module._apply_channels_last_2d()


def _park_model_if_managed(module: torch.nn.Module, device_pref: str) -> None:
    if model_management is not None and device_pref == "auto":
        off_dev = _offload_device()
        if off_dev.type == "cpu":
            module.to(off_dev)
            model_management.soft_empty_cache()


def _parse_hf_uri(selection: str, default_repo: str, default_filename: str) -> tuple[str, str]:
    rest = selection[len("hf://") :]
    parts = rest.split("/")
    if len(parts) >= 3:
        return "/".join(parts[:2]), "/".join(parts[2:])
    return default_repo, default_filename


def _resolve_weight_path(
    selection: str,
    hf_filename: str,
    companion_config: str | None = None,
    hf_repo: str = HF_DEFAULT_REPO,
) -> Path:
    if selection.startswith("hf://"):
        from huggingface_hub import hf_hub_download

        repo_id, fname = _parse_hf_uri(selection, hf_repo, hf_filename)
        sf_path = Path(hf_hub_download(repo_id=repo_id, filename=fname))
        if companion_config is not None:
            parent_prefix = "/".join(fname.split("/")[:-1])
            cfg_fname = f"{parent_prefix}/{companion_config}" if parent_prefix else companion_config
            hf_hub_download(repo_id=repo_id, filename=cfg_fname)
        return sf_path

    # Search managed `models/acemusic/` directories BEFORE arbitrary CWD-relative paths
    sel_path = Path(selection).expanduser()
    if not sel_path.is_absolute():
        for d in _get_acemusic_model_dirs():
            p = d / selection
            if p.is_file() or p.is_dir():
                return p

    if sel_path.is_file() or sel_path.is_dir():
        return sel_path

    raise FileNotFoundError(
        f"Checkpoint '{selection}' not found in ComfyUI models/acemusic/. "
        f"Select 'hf://{hf_repo}/{hf_filename}' for automatic download or place the file in models/acemusic/."
    )


def _prepare_stereo_48k(audio: dict[str, Any]) -> torch.Tensor:
    """Convert ComfyUI AUDIO dict `{'waveform': [B, C, N], 'sample_rate': int}` -> `[B, 2, N_48k]` float32."""
    wav = audio["waveform"]
    sr = int(audio["sample_rate"])
    if wav.ndim == 2:
        wav = wav.unsqueeze(0)
    wav = wav.float()
    if wav.shape[1] == 1:
        wav = wav.repeat(1, 2, 1)
    elif wav.shape[1] > 2:
        wav = wav[:, :2, :]
    if sr != TARGET_SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, TARGET_SAMPLE_RATE)
    return wav.contiguous()


class AceFlashSpecEncoderLoader:
    """Load `SpecEncoder-4096` (`AceSpecEncoderV2`, `48 kHz` stereo -> `128-D @ 25 Hz` Flash latents)."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "checkpoint": (_list_local_safetensors("spec_encoder_4096.safetensors", "encoder"),),
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
            }
        }

    RETURN_TYPES = ("ACE_SPEC_ENCODER",)
    RETURN_NAMES = ("encoder",)
    FUNCTION = "load_encoder"
    CATEGORY = "audio/ACE-Music-Flash"

    def load_encoder(self, checkpoint: str, device: str = "auto") -> tuple[AceSpecEncoderV2]:
        ckpt_path = _resolve_weight_path(
            checkpoint, "spec_encoder_4096.safetensors", companion_config="spec_encoder_config.json"
        )
        init_dev = _offload_device() if (model_management is not None and device == "auto") else _resolve_exec_device(device)
        target_dev = _resolve_exec_device(device)
        dtype = torch.bfloat16 if target_dev.type == "cuda" else torch.float32
        model = AceSpecEncoderV2.from_pretrained(ckpt_path, device=init_dev, dtype=dtype)
        model._comfy_device_pref = device  # type: ignore[attr-defined]
        return (model,)


class AceFlashSpecDecoderLoader:
    """Load upstream `ACE-Music/ACE-Music-V1-Flash` `decoder/` (`SpecDecoder`, `128-D @ 25 Hz` -> `48 kHz` stereo)."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "checkpoint": (_list_local_decoders(),),
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
            }
        }

    RETURN_TYPES = ("ACE_SPEC_DECODER",)
    RETURN_NAMES = ("decoder",)
    FUNCTION = "load_decoder"
    CATEGORY = "audio/ACE-Music-Flash"

    def load_decoder(self, checkpoint: str, device: str = "auto") -> tuple[AceFlashAudioDecoder]:
        ckpt_path = _resolve_weight_path(
            checkpoint,
            "decoder/weights.safetensors",
            companion_config="config.json",
            hf_repo=HF_UPSTREAM_REPO,
        )
        init_dev = _offload_device() if (model_management is not None and device == "auto") else _resolve_exec_device(device)
        target_dev = _resolve_exec_device(device)
        model = AceFlashAudioDecoder.from_pretrained(ckpt_path, device=init_dev)
        if target_dev.type == "cuda":
            model.model.half()
        model._comfy_device_pref = device  # type: ignore[attr-defined]
        return (model,)


class AceFlashSpecEncodeAudio:
    """Encode ComfyUI `AUDIO` into native `ACE-Music-V1-Flash` `[B, 128, T_25hz]` `LATENT` tensors."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "encoder": ("ACE_SPEC_ENCODER",),
                "audio": ("AUDIO",),
                "window_frames": ("INT", {"default": 128, "min": 32, "max": 512, "step": 16}),
                "stride_frames": ("INT", {"default": 96, "min": 16, "max": 256, "step": 16}),
            },
            "optional": {
                "decoder": ("ACE_SPEC_DECODER",),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "encode"
    CATEGORY = "audio/ACE-Music-Flash"

    @torch.inference_mode()
    def encode(
        self,
        encoder: AceSpecEncoderV2,
        audio: dict[str, Any],
        window_frames: int = 128,
        stride_frames: int = 96,
        decoder: AceFlashAudioDecoder | None = None,
    ) -> tuple[dict[str, Any]]:
        _check_interrupt()
        pref = getattr(encoder, "_comfy_device_pref", "auto")
        exec_dev = _resolve_exec_device(pref)
        _prepare_model_vram(encoder, exec_dev)
        spec_dec = None
        if decoder is not None:
            _prepare_model_vram(decoder, exec_dev)
            spec_dec = decoder.model
        try:
            wav = _prepare_stereo_48k(audio)
            eff_stride = min(int(stride_frames), int(window_frames))
            outs: list[torch.Tensor] = []
            for b in range(wav.shape[0]):
                _check_interrupt()
                lat_t128 = encoder.encode_track(
                    wav[b],
                    spec_decoder=spec_dec,
                    window_frames=int(window_frames),
                    stride_frames=eff_stride,
                    device=exec_dev,
                )
                outs.append(lat_t128.transpose(0, 1))
            z = torch.stack(outs, dim=0)
            return ({"samples": z.float().cpu().contiguous(), "type": "audio"},)
        finally:
            if decoder is not None:
                _park_model_if_managed(decoder, getattr(decoder, "_comfy_device_pref", "auto"))
            _park_model_if_managed(encoder, pref)


class AceFlashSpecDecodeAudio:
    """Decode `ACE-Music-V1-Flash` `[B, 128, T_25hz]` `LATENT` tensors back to 48 kHz stereo ComfyUI `AUDIO`."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "decoder": ("ACE_SPEC_DECODER",),
                "samples": ("LATENT",),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "decode"
    CATEGORY = "audio/ACE-Music-Flash"

    @torch.inference_mode()
    def decode(self, decoder: AceFlashAudioDecoder, samples: dict[str, Any]) -> tuple[dict[str, Any]]:
        _check_interrupt()
        pref = getattr(decoder, "_comfy_device_pref", "auto")
        exec_dev = _resolve_exec_device(pref)
        _prepare_model_vram(decoder, exec_dev)
        try:
            z = samples["samples"]
            if z.ndim == 2:
                z = z.unsqueeze(0)
            if z.shape[1] != 128 and z.shape[2] == 128:
                z = z.transpose(1, 2)
            batch_wavs = [decoder.decode_single(z[b], interrupt_fn=_check_interrupt) for b in range(z.shape[0])]
            max_n = max((w.shape[-1] for w in batch_wavs), default=0)
            padded = [
                torch.nn.functional.pad(w, (0, max_n - w.shape[-1])) if w.shape[-1] < max_n else w
                for w in batch_wavs
            ]
            out = torch.stack(padded, dim=0) if padded else torch.zeros((1, 2, 0), dtype=torch.float32)
            return ({"waveform": out.float().cpu().contiguous(), "sample_rate": TARGET_SAMPLE_RATE},)
        finally:
            _park_model_if_managed(decoder, pref)


class AceFlashSpecRefinerLoader:
    """Load `SpecRefiner-4096` (`SpecRefinerUniversal4096`, `> 4.5 kHz` Mid/Side spectral filter)."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "checkpoint": (_list_local_safetensors("spec_refiner_4096.safetensors", "refiner"),),
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
            }
        }

    RETURN_TYPES = ("ACE_SPEC_REFINER",)
    RETURN_NAMES = ("refiner",)
    FUNCTION = "load_refiner"
    CATEGORY = "audio/ACE-Music-Flash"

    def load_refiner(self, checkpoint: str, device: str = "auto") -> tuple[SpecRefinerUniversal4096]:
        # Downloads `refiner_config.json` into the exact same Hugging Face snapshot directory as `sf_path`
        # (zero symlinks or temp directories, works unprivileged on Windows, macOS, and Linux).
        sf_path = _resolve_weight_path(
            checkpoint, "spec_refiner_4096.safetensors", companion_config="refiner_config.json"
        )
        init_dev = _offload_device() if (model_management is not None and device == "auto") else _resolve_exec_device(device)
        model = SpecRefinerUniversal4096.from_export(sf_path, device=init_dev)
        model._comfy_device_pref = device  # type: ignore[attr-defined]
        return (model,)


class AceFlashSpecRefineAudio:
    """Apply `SpecRefiner-4096` upper-band spectral filter (`< 4.5 kHz` STFT bins unmodified)."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "refiner": ("ACE_SPEC_REFINER",),
                "audio": ("AUDIO",),
                "chunk_stft_frames": ("INT", {"default": 512, "min": 256, "max": 1024, "step": 64}),
                "use_cpu_pocketfft": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "refine"
    CATEGORY = "audio/ACE-Music-Flash"

    @torch.inference_mode()
    def refine(
        self,
        refiner: SpecRefinerUniversal4096,
        audio: dict[str, Any],
        chunk_stft_frames: int = 512,
        use_cpu_pocketfft: bool = True,
    ) -> tuple[dict[str, Any]]:
        _check_interrupt()
        pref = getattr(refiner, "_comfy_device_pref", "auto")
        exec_dev = _resolve_exec_device(pref)
        _prepare_model_vram(refiner, exec_dev)
        try:
            wav = _prepare_stereo_48k(audio).to(exec_dev)
            out = refiner.refine_waveform(
                wav,
                chunk_stft_frames=int(chunk_stft_frames),
                use_cpu_pocketfft=bool(use_cpu_pocketfft),
            )
            return ({"waveform": out.float().cpu().contiguous(), "sample_rate": TARGET_SAMPLE_RATE},)
        finally:
            _park_model_if_managed(refiner, pref)


NODE_CLASS_MAPPINGS = {
    "AceFlashSpecEncoderLoader": AceFlashSpecEncoderLoader,
    "AceFlashSpecEncodeAudio": AceFlashSpecEncodeAudio,
    "AceFlashSpecDecoderLoader": AceFlashSpecDecoderLoader,
    "AceFlashSpecDecodeAudio": AceFlashSpecDecodeAudio,
    "AceFlashSpecRefinerLoader": AceFlashSpecRefinerLoader,
    "AceFlashSpecRefineAudio": AceFlashSpecRefineAudio,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AceFlashSpecEncoderLoader": "Load ACE Flash SpecEncoder-4096",
    "AceFlashSpecEncodeAudio": "ACE Flash Audio to Latent (SpecEncoder-4096)",
    "AceFlashSpecDecoderLoader": "Load ACE Flash SpecDecoder-4096",
    "AceFlashSpecDecodeAudio": "ACE Flash Latent to Audio (SpecDecoder-4096)",
    "AceFlashSpecRefinerLoader": "Load ACE Flash SpecRefiner-4096",
    "AceFlashSpecRefineAudio": "ACE Flash Upper-Band Polish (SpecRefiner-4096)",
}
