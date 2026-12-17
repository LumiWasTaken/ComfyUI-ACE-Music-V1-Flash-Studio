"""ComfyUI nodes for ACE-Music-V1-Flash-Studio:
  - AceFlashSpecEncoderLoader: Load `spec_encoder_4096.safetensors` (local or Hugging Face auto-download).
  - AceFlashSpecEncodeAudio:   Encode 48 kHz stereo ComfyUI AUDIO -> native Flash `[B, 128, T_25hz]` LATENT.
  - AceFlashSpecRefinerLoader: Load `spec_refiner_4096.safetensors` + `refiner_config.json`.
  - AceFlashSpecRefineAudio:   Apply `> 4.5 kHz` Mid/Side spectral filter (`< 4.5 kHz` STFT bins unmodified).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import torch
import torchaudio

from .models.ace_spec_encoder_v2 import AceSpecEncoderV2
from .models.spec_refiner_universal import SpecRefinerUniversal4096

HF_DEFAULT_REPO = "Luni/ACE-Music-V1-Flash-Studio"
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
    dirs: list[Path] = []
    if folder_paths is not None:
        base = Path(folder_paths.models_dir) / "acemusic"
        base.mkdir(parents=True, exist_ok=True)
        if "acemusic" not in folder_paths.folder_names_and_paths:
            folder_paths.add_model_folder_path("acemusic", str(base))
        for p in folder_paths.get_folder_paths("acemusic"):
            dirs.append(Path(p))
    if env_dir := os.environ.get("ACEMUSIC_STUDIO_MODELS_DIR", "").strip():
        dirs.append(Path(env_dir).expanduser())
    dirs.append(Path.home() / ".cache" / "acemusic" / "models" / "studio")
    return dirs


def _list_local_safetensors(default_name: str) -> list[str]:
    found: list[str] = [f"hf://{HF_DEFAULT_REPO}/{default_name}"]
    seen = set(found)
    for d in _get_acemusic_model_dirs():
        if d.is_dir():
            for p in sorted(d.glob("*.safetensors")):
                if p.name not in seen:
                    found.append(p.name)
                    seen.add(p.name)
    return found


def _resolve_device(device_choice: str) -> torch.device:
    if device_choice == "cpu":
        return torch.device("cpu")
    if device_choice == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_management is not None:
        return model_management.get_torch_device()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_weight_path(selection: str, hf_filename: str, hf_repo: str = HF_DEFAULT_REPO) -> Path:
    if selection.startswith("hf://"):
        from huggingface_hub import hf_hub_download

        rest = selection[len("hf://") :]
        parts = rest.split("/")
        repo_id = "/".join(parts[:2]) if len(parts) >= 3 else hf_repo
        fname = "/".join(parts[2:]) if len(parts) >= 3 else hf_filename
        return Path(hf_hub_download(repo_id=repo_id, filename=fname))

    candidate = Path(selection).expanduser()
    if candidate.is_file():
        return candidate

    for d in _get_acemusic_model_dirs():
        p = d / selection
        if p.is_file():
            return p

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
                "checkpoint": (_list_local_safetensors("spec_encoder_4096.safetensors"),),
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
            }
        }

    RETURN_TYPES = ("ACE_SPEC_ENCODER",)
    RETURN_NAMES = ("encoder",)
    FUNCTION = "load_encoder"
    CATEGORY = "audio/ACE-Music-Flash"

    def load_encoder(self, checkpoint: str, device: str = "auto") -> tuple[AceSpecEncoderV2]:
        ckpt_path = _resolve_weight_path(checkpoint, "spec_encoder_4096.safetensors")
        dev = _resolve_device(device)
        model = AceSpecEncoderV2.from_pretrained(ckpt_path, device=dev)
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
            }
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
    ) -> tuple[dict[str, torch.Tensor]]:
        wav = _prepare_stereo_48k(audio)
        stride_frames = min(stride_frames, window_frames)
        if wav.shape[-1] > window_frames * encoder.SAMPLES_PER_LATENT:
            z = encoder.encode_full_song_overlap(
                wav, window_frames=window_frames, stride_frames=stride_frames
            )
        else:
            z = encoder.encode(wav)
        # Native ComfyUI audio latent dictionary (`samples`: [B, 128, T_25hz] float32 on CPU)
        return ({"samples": z.float().cpu().contiguous()},)


class AceFlashSpecRefinerLoader:
    """Load `SpecRefiner-4096` (`SpecRefinerUniversal4096`, `> 4.5 kHz` Mid/Side spectral filter)."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "checkpoint": (_list_local_safetensors("spec_refiner_4096.safetensors"),),
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
            }
        }

    RETURN_TYPES = ("ACE_SPEC_REFINER",)
    RETURN_NAMES = ("refiner",)
    FUNCTION = "load_refiner"
    CATEGORY = "audio/ACE-Music-Flash"

    def load_refiner(self, checkpoint: str, device: str = "auto") -> tuple[SpecRefinerUniversal4096]:
        sf_path = _resolve_weight_path(checkpoint, "spec_refiner_4096.safetensors")
        cfg_path = sf_path.with_name("refiner_config.json")
        if not cfg_path.is_file() and checkpoint.startswith("hf://"):
            from huggingface_hub import hf_hub_download

            cfg_dl = Path(hf_hub_download(repo_id=HF_DEFAULT_REPO, filename="refiner_config.json"))
            tmp_dir = Path(tempfile.mkdtemp(prefix="ace_comfy_refiner_"))
            (tmp_dir / "refiner_config.json").write_bytes(cfg_dl.read_bytes())
            (tmp_dir / "spec_refiner_4096.safetensors").symlink_to(sf_path)
            load_target: Path = tmp_dir
        else:
            load_target = sf_path
        dev = _resolve_device(device)
        model = SpecRefinerUniversal4096.from_export(load_target, device=dev)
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
        dev = next(refiner.parameters()).device
        wav = _prepare_stereo_48k(audio).to(dev)
        out = refiner.refine_waveform(
            wav,
            chunk_stft_frames=chunk_stft_frames,
            use_cpu_pocketfft=use_cpu_pocketfft,
        )
        return ({"waveform": out.float().cpu().contiguous(), "sample_rate": TARGET_SAMPLE_RATE},)


NODE_CLASS_MAPPINGS = {
    "AceFlashSpecEncoderLoader": AceFlashSpecEncoderLoader,
    "AceFlashSpecEncodeAudio": AceFlashSpecEncodeAudio,
    "AceFlashSpecRefinerLoader": AceFlashSpecRefinerLoader,
    "AceFlashSpecRefineAudio": AceFlashSpecRefineAudio,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AceFlashSpecEncoderLoader": "Load ACE Flash SpecEncoder-4096",
    "AceFlashSpecEncodeAudio": "ACE Flash Audio to Latent (SpecEncoder-4096)",
    "AceFlashSpecRefinerLoader": "Load ACE Flash SpecRefiner-4096",
    "AceFlashSpecRefineAudio": "ACE Flash Upper-Band Polish (SpecRefiner-4096)",
}
