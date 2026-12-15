"""链全片拼接（plan §10.4 Phase 4）：把一条 continuation 链各段的 mp4 按链序拼成一条全片。

单趟重编码（不做 packet copy）：各段 x264/aac 参数相同但编码状态不同，包级拼接会撞
SPS/PPS / edit-list 的边角，接缝要干净就得一趟统一编码。流式解码→编码：内存不随链长
涨（逐帧过编码器）。fps / 画布 / 采样率取首段 —— 链规则保证各段一致（continuation 的
几何校验同画布同帧率才放行）。

失败显式 raise；调用方（作业写侧钩子）兜住落 metrics，不砸作业（拼接是便利产物，
段产物才是正主）。
"""
from pathlib import Path

import numpy as np


def concat_mp4s(paths, out_path):
    """按 `paths` 顺序拼成一条 mp4 写到 `out_path`，返回 out_path。"""
    import av

    srcs = [Path(p) for p in paths]
    if not srcs:
        raise ValueError("concat_mp4s: no input segments")
    for p in srcs:
        if not p.is_file():
            raise FileNotFoundError(f"concat source missing: {p}")
    with av.open(str(srcs[0])) as first:
        vs = first.streams.video[0]
        fps = int(float(vs.average_rate)) if vs.average_rate else 24
        width, height = int(vs.width), int(vs.height)
        has_audio = bool(first.streams.audio)
        audio_sr = int(float(first.streams.audio[0].rate)) if (
            has_audio and first.streams.audio[0].rate) else 0
    out = av.open(str(out_path), "w")
    try:
        v_out = out.add_stream("libx264", rate=fps)
        v_out.width, v_out.height, v_out.pix_fmt = width, height, "yuv420p"
        a_out = out.add_stream("aac", rate=audio_sr) if (has_audio and audio_sr) else None
        if a_out is not None:
            a_out.layout = "stereo"
        for p in srcs:
            with av.open(str(p)) as src:
                # 与 write_mp4 同一条已验口径：解码帧转 numpy 再 from_ndarray(rgb24) 编码
                # （直接 reformat(yuv420p) 喂编码器在 pyav 19 上 mux EINVAL，实测踩中）。
                # 单趟 demux 按分流解码：同一容器上先后两次 decode() 会让第二趟从 EOF 起
                # 包（音轨一帧都拿不到），实测踩中。
                vstream = src.streams.video[0]
                astream = src.streams.audio[0] if src.streams.audio else None
                for packet in src.demux():
                    if packet.stream is vstream:
                        for frame in vstream.decode(packet):
                            arr = frame.to_ndarray(format="rgb24")
                            for pkt in v_out.encode(
                                    av.VideoFrame.from_ndarray(arr, format="rgb24")):
                                out.mux(pkt)
                    elif (a_out is not None and astream is not None
                          and packet.stream is astream):
                        for frame in astream.decode(packet):
                            # 与 write_mp4 同款：float (channels, samples) → s16 numpy →
                            # from_ndarray 喂 aac（fltp 帧直喂编码器在 pyav 19 上 mux
                            # EINVAL，实测踩中；AudioFrame.to_ndarray 也不收 format 参数）
                            arr = frame.to_ndarray()
                            stereo = np.clip(arr.T * 32767.0, -32768.0, 32767.0).astype("int16")
                            aframe = av.AudioFrame.from_ndarray(
                                stereo.reshape(1, -1), format="s16", layout="stereo")
                            aframe.sample_rate = int(frame.sample_rate)
                            for pkt in a_out.encode(aframe):
                                out.mux(pkt)
        for pkt in v_out.encode():
            out.mux(pkt)
        if a_out is not None:
            for pkt in a_out.encode():
                out.mux(pkt)
    finally:
        out.close()
    return out_path