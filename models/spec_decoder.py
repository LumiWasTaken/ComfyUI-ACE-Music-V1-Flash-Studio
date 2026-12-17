"""Standalone PyTorch spectral audio decoder (`SpecDecoder` from `EAR_VAE2`, Apache-2.0) for ACE-Music-V1-Flash."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm
from torch.nn.utils.parametrize import remove_parametrizations


def istft_center_true(
    x_spec: torch.Tensor,
    n_fft: int,
    hop_length: int,
    win_length: int,
    window: torch.Tensor,
    original_length: int,
) -> torch.Tensor:
    pad_right = hop_length // 2
    wav = torch.istft(
        x_spec,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        length=original_length + pad_right,
        onesided=True,
    )
    return wav[:, :original_length]


class SnakeBeta2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_freq_bins: int,
        alpha: float = 1.0,
        alpha_trainable: bool = True,
        alpha_logscale: bool = True,
        shared_across_channels: bool = True,
    ) -> None:
        super().__init__()
        self.alpha_logscale = alpha_logscale
        self.shared = shared_across_channels
        self.eps = 1e-9
        param_shape = (num_freq_bins,) if self.shared else (in_channels, num_freq_bins)
        freqs = torch.linspace(0, 24000, num_freq_bins + 1)[:-1]
        init_a = torch.log(freqs / freqs.mean() + 1e-6) if alpha_logscale else torch.ones(*param_shape)
        init_b = torch.zeros(*param_shape) if alpha_logscale else torch.ones(*param_shape)
        self.alpha = nn.Parameter(init_a * alpha, requires_grad=alpha_trainable)
        self.beta = nn.Parameter(init_b * alpha, requires_grad=alpha_trainable)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = (1, 1, 1, -1) if self.shared else (1, -1, 1, -1)
        a = self.alpha.view(shape)
        b = self.beta.view(shape)
        if self.alpha_logscale:
            a, b = torch.exp(a), torch.exp(b)
        y = x * a
        torch.sin(y, out=y)
        y.mul_(y).mul_(1.0 / (b + self.eps)).add_(x)
        return y


class SnakeBeta1d(nn.Module):
    def __init__(self, in_features: int, alpha: float = 1.0, alpha_trainable: bool = True, alpha_logscale: bool = True) -> None:
        super().__init__()
        self.alpha_logscale = alpha_logscale
        self.no_div_by_zero = 1e-9
        init = torch.zeros(in_features) if alpha_logscale else torch.ones(in_features)
        self.alpha = nn.Parameter(init.clone() * alpha, requires_grad=alpha_trainable)
        self.beta = nn.Parameter(init.clone() * alpha, requires_grad=alpha_trainable)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.view(1, -1, 1)
        beta = self.beta.view(1, -1, 1)
        if self.alpha_logscale:
            alpha, beta = torch.exp(alpha), torch.exp(beta)
        y = x * alpha
        torch.sin(y, out=y)
        y.mul_(y).mul_(1.0 / (beta + self.no_div_by_zero)).add_(x)
        return y


class _FoldedSnake(nn.Module):
    def __init__(self, snake: SnakeBeta1d | SnakeBeta2d) -> None:
        super().__init__()
        self.register_buffer("alpha", torch.empty_like(snake.alpha))
        self.register_buffer("inverse_beta", torch.empty_like(snake.beta))
        self.shape = (1, -1, 1) if isinstance(snake, SnakeBeta1d) else (1, 1, 1, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.view(self.shape)
        inverse_beta = self.inverse_beta.view(self.shape)
        y = x * alpha
        torch.sin(y, out=y)
        y.mul_(y).mul_(inverse_beta).add_(x)
        return y


class DecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, int] = (1, 1),
        num_freq_bins: int = 8,
        act_fn: str = "snake",
    ) -> None:
        super().__init__()
        self.act = SnakeBeta2d(out_channels, num_freq_bins=num_freq_bins) if act_fn == "snake" else nn.SiLU()
        t_s, f_s = stride
        self.conv1 = weight_norm(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
        kt, pt = max(3, 2 * t_s), (max(3, 2 * t_s) - t_s) // 2
        kf, pf = max(3, 2 * f_s), (max(3, 2 * f_s) - f_s) // 2
        self.transposed_conv = weight_norm(
            nn.ConvTranspose2d(out_channels, out_channels, kernel_size=(kt, kf), padding=(pt, pf), stride=stride)
        )
        self.has_shortcut = (in_channels != out_channels) or (stride != (1, 1))
        self.stride = stride
        if self.has_shortcut:
            self.projection = weight_norm(nn.Conv2d(in_channels, out_channels, kernel_size=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = self.projection(x) if self.has_shortcut else x
        if self.stride != (1, 1):
            shortcut = F.interpolate(shortcut, scale_factor=self.stride, mode="nearest")
        x = self.conv1(self.act(x))
        x = self.transposed_conv(self.act(x))
        if x.shape[2] != shortcut.shape[2] or x.shape[3] != shortcut.shape[3]:
            st = (x.shape[2] - shortcut.shape[2]) // 2
            sf = (x.shape[3] - shortcut.shape[3]) // 2
            x = x[:, :, st : st + shortcut.shape[2], sf : sf + shortcut.shape[3]]
        return x + shortcut


class Bottleneck1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        mid = max(in_channels, out_channels)
        self.act = SnakeBeta1d(in_channels)
        self.conv1 = weight_norm(nn.Conv1d(in_channels, mid, kernel_size=1))
        self.act2 = SnakeBeta1d(mid)
        self.conv2 = weight_norm(nn.Conv1d(mid, out_channels, kernel_size=1))
        self.shortcut = weight_norm(nn.Conv1d(in_channels, out_channels, kernel_size=1)) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.act2(self.conv1(self.act(x)))) + self.shortcut(x)


class SpecDecoder(nn.Module):
    def __init__(self, C0: int = 32, D: int = 128, n_fft: int = 4096, act_fn: str = "snake") -> None:
        super().__init__()
        self.C0 = C0
        self.D = D
        rb = n_fft // 2
        self.bottleneck_block = Bottleneck1D(D, 64 * C0)
        self.pre_split_block = DecoderBlock(8 * C0, 16 * C0, stride=(1, 1), num_freq_bins=rb // 256, act_fn=act_fn)
        specs = [
            (8, 8, (2, 2), 256),
            (8, 4, (2, 2), 128),
            (4, 4, (1, 2), 64),
            (4, 4, (1, 2), 32),
            (4, 2, (1, 4), 16),
            (2, 2, (1, 2), 4),
            (2, 1, (1, 2), 2),
        ]
        self.decoder_stream = nn.ModuleList(
            [DecoderBlock(im * C0, om * C0, stride=st, num_freq_bins=rb // fd, act_fn=act_fn) for im, om, st, fd in specs]
        )
        self.output_conv = weight_norm(nn.Conv2d(C0, 2, kernel_size=(7, 7), padding=3))

    def _branch(self, z: torch.Tensor) -> torch.Tensor:
        for block in self.decoder_stream:
            z = block(z)
        return self.output_conv(z)

    def forward(self, embedding: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.bottleneck_block(embedding)
        b, _, t_out = z.shape
        z = z.reshape(b, 8 * self.C0, 8, t_out).permute(0, 1, 3, 2)
        z = self.pre_split_block(z)
        z_left, z_right = torch.chunk(z, 2, dim=1)
        return self._branch(z_left), self._branch(z_right)


def _load_folded_decoder(model: SpecDecoder, weights_path: Path) -> None:
    with safe_open(str(weights_path), framework="pt", device="cpu") as weights:
        state = {name: weights.get_tensor(name) for name in weights.keys()}
    for name, module in list(model.named_modules()):
        if isinstance(module, (SnakeBeta1d, SnakeBeta2d)):
            model.set_submodule(name, _FoldedSnake(module))
        elif isinstance(module, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
            remove_parametrizations(module, "weight", leave_parametrized=True)
            key = name + ".weight"
            value = state[key]
            if value.ndim == 2:
                value = value.reshape(module.weight.shape)
            elif isinstance(module, nn.ConvTranspose2d):
                value = value.permute(3, 0, 1, 2)
            else:
                value = value.permute(0, 3, 1, 2)
            state[key] = value.contiguous()
    model.load_state_dict(state, assign=True)


class AceFlashAudioDecoder(nn.Module):
    """Chunked 48 kHz stereo decoder wrapping `SpecDecoder` (`[B, 128, T_25hz]` -> `[B, 2, N_48k]`)."""

    def __init__(self, weights_path: Path, config_path: Path, device: str | torch.device = "cpu") -> None:
        super().__init__()
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        with torch.device("meta"):
            self.model = SpecDecoder(C0=int(cfg.get("width", 32)), n_fft=int(cfg.get("fft_size", 4096)))
        _load_folded_decoder(self.model, weights_path)
        self.chunk = int(cfg.get("chunk_frames", 128))
        self.overlap = int(cfg.get("chunk_overlap", 32))
        self.samples_per_latent = int(cfg.get("samples_per_latent", 1920))
        self.fft_size = int(cfg.get("fft_size", 4096))
        self.register_buffer("window", torch.hann_window(self.fft_size), persistent=False)
        self.eval().requires_grad_(False)
        dev = torch.device(device)
        if dev.type == "cuda":
            self.model.half()
        self.to(dev)

    @classmethod
    def from_pretrained(cls, weights_or_dir: Path | str, device: str | torch.device = "cpu") -> "AceFlashAudioDecoder":
        p = Path(weights_or_dir)
        if p.is_dir():
            w_p = p / "weights.safetensors"
            c_p = p / "config.json"
        else:
            w_p = p
            c_p = p.with_name("config.json")
        if not c_p.is_file():
            raise FileNotFoundError(f"Missing decoder config.json next to {w_p}")
        return cls(w_p, c_p, device=device)

    @torch.inference_mode()
    def decode_single(self, latent_128_t: torch.Tensor, interrupt_fn=None) -> torch.Tensor:
        """Decode one `[128, T]` latent sequence to `[2, T * 1920]` float32 stereo PCM."""
        dev = next(self.model.parameters()).device
        dt = next(self.model.parameters()).dtype
        lat_t_128 = latent_128_t.transpose(0, 1).to(device=dev, dtype=torch.float32)
        total = int(lat_t_128.shape[0])
        if total == 0:
            return torch.zeros((2, 0), dtype=torch.float32)
        spl = self.samples_per_latent
        last = max(0, total - self.chunk)
        starts = list(range(0, last, self.chunk - self.overlap)) + [last]
        position = 0
        pieces: list[torch.Tensor] = []
        win_cpu = self.window.cpu().float()
        for start in starts:
            if interrupt_fn is not None:
                interrupt_fn()
            end = min(total, start + self.chunk)
            stable_end = end if start == last else end - self.overlap // 2
            if stable_end * spl <= position:
                continue
            feats = lat_t_128[start:end].T.unsqueeze(0).to(dtype=dt)
            left, right = self.model(feats)
            stereo = torch.cat((left, right), dim=0).float()
            spectrum = F.pad(torch.complex(stereo[:, 0], stereo[:, 1]).transpose(1, 2), (0, 0, 0, 1))
            wav = istft_center_true(
                spectrum.cpu(), self.fft_size, 480, self.fft_size, win_cpu, (end - start) * spl
            )  # [2, chunk_samples]
            pieces.append(wav[:, position - start * spl : (stable_end - start) * spl])
            position = stable_end * spl
        return torch.cat(pieces, dim=-1).contiguous()
