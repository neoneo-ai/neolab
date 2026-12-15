"""参考视频/音频的媒体解码与官方归一化（M8b/M8c）。

口径来源 = diffusers `MiniMaxH3Ref2VASetupStep`：
  - 视频：24 fps 重采样（整帧丢/重复）-> 截断到目标帧数 -> `17n+5` 下取整 -> 按**自己**的宽高比
    resolve canvas（32 对齐、短边 768、`768*1344` 面积上限）-> LANCZOS；
  - 音频：截断到目标时长 -> mono 上混为 stereo -> 重采样到 audio VAE 的 32 kHz。

解码只做文件 -> 内存（pyav），不碰模型；归一化是纯 numpy/torch，单测可跑。
"""
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# 官方 H3 canvas 规则（`components.config.canvas_short_edge` / `canvas_max_pixels`）
CANVAS_MULTIPLE = 32
CANVAS_SHORT_EDGE = 768
CANVAS_MAX_PIXELS = 768 * 1344
FPS = 24.0
AUDIO_SAMPLE_RATE = 32000
FRAMES_CHUNK, FRAMES_BASE, LATENTS_PER_CHUNK = 17, 5, 5


def decode_video_frames(path):
    """视频文件 -> (uint8 THWC 帧, fps)。没有视频流 = ValueError。"""
    import av

    p = Path(path)
    if not p.is_file():
        raise ValueError(f"ref_video_not_found: 参考视频不存在：{p}")
    with av.open(str(p)) as container:
        if not container.streams.video:
            raise ValueError(f"ref_video_invalid: 文件没有视频流：{p.name}")
        stream = container.streams.video[0]
        fps = float(stream.average_rate or FPS)
        frames = np.stack([frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)])
    if frames.shape[0] == 0 or frames.ndim != 4 or frames.shape[3] != 3:
        raise ValueError(f"ref_video_invalid: 参考视频帧形状非法：{frames.shape}")
    return frames, fps


def decode_audio(path, sample_rate=AUDIO_SAMPLE_RATE, max_seconds=None):
    """文件音轨 -> float32 [2, samples]（已重采样到 `sample_rate`，截断到 `max_seconds`）。

    没有音轨返回 None。pyav 的 `AudioResampler` 直接出 flt/stereo/目标采样率，与官方
    "先截断、再一次重采样"只差在截断点（这里截断在重采样后的时间轴，误差 < 1 个 hop）。
    """
    import av

    p = Path(path)
    if not p.is_file():
        raise ValueError(f"ref_audio_not_found: 参考音频不存在：{p}")
    with av.open(str(p)) as container:
        if not container.streams.audio:
            return None
        stream = container.streams.audio[0]
        # 平面浮点输出：`to_ndarray()` 直接给 (2, samples)。交错格式（`flt`）会返回
        # (1, 2*samples) 的交错缓冲，按声道维拼接会把时间轴拉伸两倍（M8c 实测踩过）。
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=int(sample_rate))
        chunks = []
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(_planar_stereo(out))
        for out in resampler.resample(None):
            chunks.append(_planar_stereo(out))
    if not chunks:
        return None
    waveform = np.concatenate(chunks, axis=1).astype(np.float32)
    if waveform.shape[0] == 1:
        waveform = np.repeat(waveform, 2, axis=0)      # mono 上混为 stereo（官方口径）
    elif waveform.shape[0] != 2:
        waveform = waveform[:2]
    if max_seconds is not None:
        waveform = waveform[:, : int(max_seconds * sample_rate)]
    return torch.from_numpy(waveform)


def _planar_stereo(frame):
    """resampler 输出帧 -> float32 [2, samples]（交错缓冲就地解交）。"""
    arr = frame.to_ndarray()
    if arr.ndim == 1:
        arr = arr[None]
    if arr.shape[0] == 1 and arr.shape[1] % 2 == 0:
        return arr.reshape(-1, 2).T.copy()
    if arr.shape[0] > 2:
        return arr[:2]
    return arr


def resolve_canvas(height, width, multiple=CANVAS_MULTIPLE, short_edge=CANVAS_SHORT_EDGE,
                   max_pixels=CANVAS_MAX_PIXELS):
    """官方 `resolve_canvas_size`：短边 `short_edge`，面积上限 `max_pixels`，两轴 round 到 `multiple`。"""
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import resolve_canvas_size

    return resolve_canvas_size(width, height, multiple, short_edge, max_pixels)


def normalize_video_frames(frames, fps, num_frames, target_fps=FPS, multiple=CANVAS_MULTIPLE,
                           short_edge=CANVAS_SHORT_EDGE, max_pixels=CANVAS_MAX_PIXELS,
                           canvas=None):
    """官方参考视频归一化：24fps -> 截断 -> `17n+5` 下取整 -> canvas -> LANCZOS。

    `canvas=(height, width)` 可强制目标画布（引擎的 24G 验收档：参考视频与目标同画布，
    官方是"按参考自己的比例 resolve 到 768 短边"，显存账见 reports/h3/ref2va.md）。
    返回 uint8 THWC；帧数是 `17n+5`（n>=1，视频 VAE 的 encode 几何）。
    """
    if fps <= 0:
        raise ValueError(f"ref_video_invalid: 参考视频帧率非法：{fps}")
    frames = np.asarray(frames)
    if frames.dtype != np.uint8:
        frames = (frames * 255.0).round().clip(0, 255).astype(np.uint8)
    if frames.ndim != 4 or frames.shape[3] != 3:
        raise ValueError(f"ref_video_invalid: 参考视频帧形状非法：{frames.shape}")
    # 24 fps 网格：每帧保持到下一帧的槽位（与 ffmpeg fps 滤镜同口径）
    if abs(fps - target_fps) > 1e-6:
        scale = target_fps / fps
        slots = np.floor(np.arange(frames.shape[0]) * scale + 0.5).astype(np.int64)
        keep = np.diff(slots, append=math.floor(frames.shape[0] * scale + 0.5))
        frames = np.repeat(frames, keep, axis=0)
    frames = frames[:num_frames]
    n = (frames.shape[0] - FRAMES_BASE) // FRAMES_CHUNK
    if n < 1:
        raise ValueError(
            f"ref_video_invalid: 参考视频有效帧数 {frames.shape[0]} < {FRAMES_BASE + FRAMES_CHUNK}"
            f"（视频 VAE 的 17n+5 下界，n>=1）")
    frames = frames[: n * FRAMES_CHUNK + FRAMES_BASE]
    if canvas is not None:
        height, width = int(canvas[0]), int(canvas[1])
    else:
        height, width = resolve_canvas(frames.shape[1], frames.shape[2], multiple, short_edge,
                                       max_pixels)
    if frames.shape[1:3] != (height, width):
        frames = np.stack([np.asarray(Image.fromarray(f).resize((width, height), Image.LANCZOS))
                           for f in frames])
    return frames


def sample_video_blocks(frames, fps=FPS, sample_fps=2.0, temporal_patch=2):
    """参考视频的视觉塔读法：2 fps 采样 + temporal_patch 组合并 + 每块时间戳（官方原式）。

    返回 `(sampled_frames, block_timestamps)`；`len(block_timestamps)` 是视觉块数，
    每块的 token 数 = `(H/32)*(W/32)`（由 patchify 的网格给出）。
    """
    stride = fps / sample_fps
    indices, cursor = [], 0.0
    while round(cursor) < frames.shape[0]:
        if not indices or round(cursor) > indices[-1]:
            indices.append(round(cursor))
        cursor += stride
    if len(indices) < temporal_patch:
        minimum = round((temporal_patch - 1) * stride) + 1
        raise ValueError(
            f"ref_video_invalid: 参考视频在 {sample_fps:g}fps 采样、每 {temporal_patch} 帧合并，"
            f"至少需要 {minimum} 帧（当前 {frames.shape[0]}）")
    timestamps = [index / sample_fps for index in range(len(indices))]
    timestamps += [timestamps[-1]] * (-len(timestamps) % temporal_patch)
    block_timestamps = [
        (timestamps[index] + timestamps[index + temporal_patch - 1]) / 2
        for index in range(0, len(timestamps), temporal_patch)
    ]
    return [frames[index] for index in indices], block_timestamps


def media_package_id(path):
    """媒体包内容寻址 id（continuation 记录键，plan §10.3 D4）：
    sha256(逐流参数 + 逐包 (流号, pts, dts, size, 关键帧标志))。

    改名/移动/remux 保 id（包原样拷贝、参数不变）；重编码/裁剪失效（包结构变）。
    元数据口径（同 FreeVideo「媒体包 JSON」）：不读 payload 字节、demux 零解码，
    代价与文件大小无关。文件不存在 = ValueError（调用方显式失败，不猜）。
    """
    import hashlib
    import json

    import av

    p = Path(path)
    if not p.is_file():
        raise ValueError(f"media_not_found: 媒体文件不存在：{p}")
    digest = hashlib.sha256()
    with av.open(str(p)) as container:
        for stream in container.streams:
            params = {"index": stream.index, "type": stream.type,
                      "codec": str(getattr(stream.codec_context, "name", "") or "")}
            for attr in ("width", "height", "sample_rate", "channels"):
                value = getattr(stream, attr, None)
                if value:
                    params[attr] = int(value)
            digest.update(json.dumps(params, sort_keys=True).encode("utf-8"))
        for packet in container.demux():
            digest.update("|".join(str(v) for v in (
                packet.stream.index, packet.pts, packet.dts, packet.size,
                int(bool(packet.is_keyframe)))).encode("utf-8"))
            digest.update(b"\n")
    return digest.hexdigest()
