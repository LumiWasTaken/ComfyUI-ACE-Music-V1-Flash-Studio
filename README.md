# ComfyUI-ACE-Music-V1-Flash-Studio

> **Local Community Derivative Notice:** These ComfyUI custom nodes are an **offline, local community extension** built for the community-licensed weights of **[ACE Music](https://acemusic.ai)** (`ACE Music v1 Flash`). They run locally on your own hardware — **this is not the hosted `acemusic.ai` cloud service**, and it is **not affiliated with, sponsored by, or endorsed by TimeDomain, Inc.**
>
> *ACE Music v1 Flash is licensed under the ACE Music v1 Flash Community License Agreement, Copyright © 2026 TimeDomain, Inc. All Rights Reserved.*

Standalone ComfyUI custom nodes (`ComfyUI 0.48+`) that bring **`SpecEncoder-4096`** (`48 kHz` stereo audio -> native `128-D @ 25 Hz` Flash latents, `84.15M` parameters) and **`SpecRefiner-4096`** (`> 4.5 kHz` Mid/Side spectral filter, `23.50M` parameters) into ComfyUI audio graphs — with **no `vllm` dependency** and automatic Hugging Face weight download.

- **Companion Weights & Audio Demos:** [`huggingface.co/Luni/ACE-Music-V1-Flash-Studio`](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio)
- **Full Studio CLI & Gradio Workbench:** [`github.com/LumiWasTaken/ACE-Music-V1-Flash`](https://github.com/LumiWasTaken/ACE-Music-V1-Flash)
- **Interactive Synchronized A/B Player:** [`huggingface.co/spaces/Luni/ACE-Music-Studio`](https://huggingface.co/spaces/Luni/ACE-Music-Studio)

---

## Why This Pack Exists

Stock `ACE-Music-V1-Flash` (including single-file BF16 ComfyUI repacks) ships a **decode-only** `SpecDecoder` with no audio-to-latent encoder. This node pack adds direct waveform encoding into the native `[B, 128, T_25hz]` latent space so you can feed external WAV/MP3/FLAC tracks into ComfyUI audio restyling, inpainting, and continuation workflows, plus an optional `> 4.5 kHz` Mid/Side spectral filter on decoded tracks.

---

## Included Nodes (`audio/ACE-Music-Flash`)

- **`Load ACE Flash SpecEncoder-4096` (`AceFlashSpecEncoderLoader`)**  
  Loads `spec_encoder_4096.safetensors` + `spec_encoder_config.json` (`84,154,124` parameters) from `ComfyUI/models/acemusic/` or auto-downloads from [`Luni/ACE-Music-V1-Flash-Studio`](https://huggingface.co/Luni/ACE-Music-V1-Flash-Studio).

- **`ACE Flash Audio to Latent (SpecEncoder-4096)` (`AceFlashSpecEncodeAudio`)**  
  Takes any ComfyUI `AUDIO` (`LoadAudio`, etc.), converts to `48 kHz` stereo, and encodes via overlap-crossfaded `AceSpecEncoderV2` into a standard ComfyUI audio `LATENT` (`{"samples": [B, 128, T_25hz], "type": "audio"}` at `25 Hz`). Optionally accepts `decoder` (`ACE_SPEC_DECODER`) to enable closed-loop `z1` spectral residual correction (`residual_corrector`). Takes `< 0.5 s` for a `~3 min` track on a simple RTX 5090.

- **`Load ACE Flash SpecDecoder-4096` (`AceFlashSpecDecoderLoader`)**  
  Loads the upstream [`ACE-Music/ACE-Music-V1-Flash`](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) `decoder/` (`weights.safetensors` + `config.json`) locally or via Hugging Face auto-download.

- **`ACE Flash Latent to Audio (SpecDecoder-4096)` (`AceFlashSpecDecodeAudio`)**  
  Decodes `[B, 128, T_25hz]` Flash `LATENT` tensors back to `48 kHz` stereo ComfyUI `AUDIO`, allowing end-to-end latent roundtrips, closed-loop `z1` encoding, and latent-space audio manipulation inside ComfyUI.

- **`Load ACE Flash SpecRefiner-4096` (`AceFlashSpecRefinerLoader`)**  
  Loads `spec_refiner_4096.safetensors` + `refiner_config.json` (`23,496,515` parameters, `1,000`-step checkpoint) from `ComfyUI/models/acemusic/` or auto-downloads from Hugging Face.

- **`ACE Flash Upper-Band Polish (SpecRefiner-4096)` (`AceFlashSpecRefineAudio`)**  
  Leaves complex STFT bins `0..384` (`< 4.5 kHz`) unmodified (`~72.55 dB` `stft -> istft` roundtrip SI-SDR) and applies a bounded `[0.03, 1.00]` (`-30 dB` floor, `<= 0 dB` ceiling) Mid mask plus odd-equivariant Mid-to-Side quadrature rotation above `4.5 kHz` (defaults to CPU `pocketfft` iSTFT to avoid CUDA `cuFFT` `24 kHz` leakage). Takes `< 0.5 s` for a `~3 min` track on a simple RTX 5090.

---

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/LumiWasTaken/ComfyUI-ACE-Music-V1-Flash-Studio.git
cd ComfyUI-ACE-Music-V1-Flash-Studio
pip install -r requirements.txt
```

Restart ComfyUI. On first run, leave the loader dropdown on `hf://Luni/ACE-Music-V1-Flash-Studio/...` to auto-download the `.safetensors` weights into your Hugging Face cache, or place `spec_encoder_4096.safetensors` (+ `spec_encoder_config.json`) and `spec_refiner_4096.safetensors` (+ `refiner_config.json`) manually in `ComfyUI/models/acemusic/`.

---

## License & Attribution

- **Node & Wrapper Source Code:** Licensed under the **Apache License 2.0** (`LICENSE`).
- **Companion Model Weights (`spec_encoder_4096.safetensors`, `spec_refiner_4096.safetensors`):** Distributed as Model Derivatives under the **[ACE Music v1 Flash Community License Agreement](LICENSE-WEIGHTS)** (included verbatim in `LICENSE-WEIGHTS` and `NOTICE`).
- **Acceptable Use (§5 & Exhibit A):** Do not imitate the voice, name, or likeness of any real singer or person without explicit prior consent, and do not use the weights or outputs to train unrelated AI models. Provided **"AS IS"** without warranty.
