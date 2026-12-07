"""H3 采样口径常量与 sigma 数学（parity-critical，逐位对标 ComfyUI）。

从 `render_h3.py`（M2 心跳驱动）拆出来的**口径部分**：驱动代码在
`scripts/spike/m2_m4_heartbeat.py`，这里只留被对标测试与冒烟脚本复用的常量与函数。

`comfy_simple_sigmas` / `time_shift_sigma` 是 parity 的判据（账在 `tests/test_m3_parity.py`
与 `reports/h3/vram-quality.md`；原引的 `reports/M3_parity.md` 是历史件，已不在库）：
改动会直接改变数值，动它之前先看 tests/test_m3_parity.py 与 tests/test_engine_video.py。
"""
import torch

CKPT = r"F:\models\diffusion_models\MiniMaxH3\minimax_h3_ref2va_int8_convrot.safetensors"
VIDEO_VAE = r"F:\models\vae\minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE = r"F:\models\vae\minimax_h3_audio_vae_fp32.safetensors"

TEXT_LEN = 128
VIDEO_TAG, AUDIO_TAG = 0, 2
PATCH = (1, 2, 2)
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)
FPS = 24
SAMPLE_RATE = 44100


def comfy_simple_sigmas(steps, shift=12.0, table=1000):
    """复刻 ComfyUI BasicScheduler('simple')：从 shift 后的 1000 步表均匀取值。"""
    u = torch.arange(1, table + 1, dtype=torch.float64) / table
    tab = shift * u / (1.0 + (shift - 1.0) * u)
    ss = table / steps
    out = [float(tab[-(1 + int(x * ss))]) for x in range(steps)]
    out.append(0.0)
    return out


def time_shift_sigma(sigma, from_shift, to_shift):
    """ComfyUI 同款 sigma 平移：σ' = s2·b/(1+(s2-1)b)，b 为 s1 域的反演底。"""
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)
