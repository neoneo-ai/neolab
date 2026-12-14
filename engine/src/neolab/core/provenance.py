"""出处内嵌（provenance）：request JSON 写进产物自己的元数据，产物旁不再有 sidecar `.json`。

为什么要它：分享 / 复跑 / 管理都围着产物转 —— 旁车 `.json` 一挪就丢、一删就没，输出目录
还成对地乱。ComfyUI 把 prompt/workflow 嵌进 PNG 的 tEXt chunk 是同一思路；neolab 只嵌
**request**（复现这一发所需的全部请求位），metrics 走易失账本（响应 JSON / 作业快照 /
`timings.jsonl` / stderr perflog），不进产物。

三条口径：
1. **键名统一 `neolab`**，值 = 紧凑 JSON 信封 `{"v": 1, "request": {...}}`；
2. **载体按容器走**：PNG = zTXt/iTXt 文本 chunk（PIL `PngInfo.add_text(..., zip=True)`，
   读回 `Image.open().text`）；MP4 = moov/udta 下的 `uuid` user-data box —— PyAV 19 的
   `container.metadata` 是只读视图、写不进 muxer（实测 av 19.0.2），所以 MP4 走盒级
   后处理注入（moov 必须是最后一个盒 = pyav 默认布局，否则放弃并 warning）；
3. **内嵌失败不砸作业**：出处是附加不是产物 —— 与 `timing_log.py` 同一条纪律，写不进去
   落一条 warning、产物照常；读回永不抛（读不出 / 没嵌过 = None）。
"""
import json
import logging
import os
import struct
from pathlib import Path

logger = logging.getLogger(__name__)

EMBED_KEY = "neolab"
SCHEMA_V = 1

# `uuid` user-data box 的 16 字节标识：ASCII "neolab-req" + 零填充（自描述、可 grep）。
META_UUID = bytes.fromhex("6e656f6c61622d726571000000000000")

_MP4_EXTS = (".mp4", ".mov", ".m4v")


def request_json(req):
    """请求的出处 JSON：`{"v": 1, "request": {...}}` 紧凑串（非 ASCII 原样 UTF-8）。"""
    return json.dumps({"v": SCHEMA_V, "request": req.to_dict()},
                      ensure_ascii=False, separators=(",", ":"), default=str)


def png_info(req):
    """PIL `save(pnginfo=...)` 用的 PngInfo：出处进 zTXt/iTXt 文本 chunk（键 `neolab`）。"""
    from PIL import PngImagePlugin
    info = PngImagePlugin.PngInfo()
    info.add_text(EMBED_KEY, request_json(req), zip=True)
    return info


def _iter_bytes_boxes(data, start, end):
    """`data[start:end)` 内的连续盒：yield (type, 盒起点, 体起点, 盒终点)；截断/畸形即停。"""
    off = start
    while off + 8 <= end:
        size = int.from_bytes(data[off:off + 4], "big")
        btype = bytes(data[off + 4:off + 8])
        hdr = 8
        if size == 1:
            if off + 16 > end:
                return
            size = int.from_bytes(data[off + 8:off + 16], "big")
            hdr = 16
        elif size == 0:
            size = end - off
        if size < hdr or off + size > end:
            return
        yield btype, off, off + hdr, off + size
        off += size


def _iter_file_boxes(fh, start, end):
    """同 `_iter_bytes_boxes`，但走文件句柄（读侧不全量进内存）。"""
    off = start
    while off + 8 <= end:
        fh.seek(off)
        hdr = fh.read(8)
        if len(hdr) < 8:
            return
        size = int.from_bytes(hdr[:4], "big")
        btype = hdr[4:]
        head = 8
        if size == 1:
            ext = fh.read(8)
            if len(ext) < 8:
                return
            size = int.from_bytes(ext, "big")
            head = 16
        elif size == 0:
            size = end - off
        if size < head or off + size > end:
            return
        yield btype, off, off + head, off + size
        off += size


def inject_mp4_metadata(path, payload):
    """把 payload（JSON 串）注入 mp4 的 moov/udta：新建/扩充 `uuid` user-data box。

    返回 True = 已嵌入；False = 放弃（moov 不是最后一个盒 / 64 位 size / IO 失败，
    各落一条 warning —— 出处是附加，不砸作业）。盒级重写只动 moov 及其 size 字段，
    mdat 与采样表偏移不受影响（moov 在尾、注入点在 moov 内）。
    """
    path = Path(path)
    try:
        data = path.read_bytes()
        n = len(data)
        moov = None
        for btype, bs, body, be in _iter_bytes_boxes(data, 0, n):
            if btype == b"moov":
                moov = (bs, body, be)
        if moov is None or moov[2] != n or (moov[1] - moov[0]) != 8:
            logger.warning("mp4 出处未内嵌（%s）：moov 缺失 / 不是最后一个盒 / 64 位 size 字段", path)
            return False
        moov_start, moov_body, moov_end = moov
        pb = payload.encode("utf-8")
        # uuid box = 8 字节盒头（size+type）+ 16 字节 UUID + 负载；size 字段覆盖整盒。
        uuid_box = struct.pack(">I", 24 + len(pb)) + b"uuid" + META_UUID + pb
        udta = None
        for btype, bs, body, be in _iter_bytes_boxes(data, moov_body, moov_end):
            if btype == b"udta":
                udta = (bs, body, be)
                break
        head = ((moov_end - moov_start), data[moov_start + 4:moov_body])
        if udta is None:
            # 新建 udta：整盒 = 8 字节盒头 + uuid box；moov 跟着长整盒。
            udta_box = struct.pack(">I", 8 + len(uuid_box)) + b"udta" + uuid_box
            out = bytearray(data[:moov_start])
            out += (head[0] + len(udta_box)).to_bytes(4, "big") + head[1]
            for btype, bs, body, be in _iter_bytes_boxes(data, moov_body, moov_end):
                out += data[bs:be]
            out += udta_box
        else:
            # 扩既有 udta：尾部追加 uuid box；moov 跟着长 uuid box 那么多。
            u_start, u_body, u_end = udta
            out = bytearray(data[:moov_start])
            out += (head[0] + len(uuid_box)).to_bytes(4, "big") + head[1]
            for btype, bs, body, be in _iter_bytes_boxes(data, moov_body, moov_end):
                if bs == u_start:
                    out += ((u_end - u_start + len(uuid_box)).to_bytes(4, "big")
                            + data[u_start + 4:u_body] + data[u_body:u_end] + uuid_box)
                else:
                    out += data[bs:be]
        tmp = path.with_name(path.name + ".meta.tmp")
        tmp.write_bytes(bytes(out))
        os.replace(tmp, path)
        return True
    except OSError as exc:
        logger.warning("mp4 出处未内嵌（%s）：%s", path, exc)
        return False


def _read_mp4_payload(path):
    """走盒结构找 `uuid`/META_UUID 的负载（moov 直属或 udta 内）；找不到 = None。"""
    with Path(path).open("rb") as fh:
        n = fh.seek(0, 2)
        for btype, bs, body, be in _iter_file_boxes(fh, 0, n):
            if btype != b"moov":
                continue
            for t2, bs2, body2, be2 in _iter_file_boxes(fh, body, be):
                if t2 == b"uuid" and _uuid_matches(fh, body2, be2):
                    return fh.read(be2 - body2 - 16).decode("utf-8", "replace")
                if t2 == b"udta":
                    for t3, bs3, body3, be3 in _iter_file_boxes(fh, body2, be2):
                        if t3 == b"uuid" and _uuid_matches(fh, body3, be3):
                            return fh.read(be3 - body3 - 16).decode("utf-8", "replace")
            break
    return None


def _uuid_matches(fh, body, end):
    fh.seek(body)
    head = fh.read(16)
    return len(head) == 16 and head == META_UUID


def read_request(path):
    """从产物读回出处信封 `{"v": 1, "request": {...}}`；读不出 / 没嵌过 / 形状不对 = None。

    PNG 走文本 chunk（tEXt/zTXt/iTXt 都认，PIL 统一解进 `.text`）；MP4 走 moov/udta 的
    `uuid` box。复跑 = 把 `request` 喂回 `schema.from_dict` / CLI flag。
    """
    path = Path(path)
    try:
        suffix = path.suffix.lower()
        if suffix == ".png":
            from PIL import Image
            with Image.open(path) as im:
                raw = (im.text or {}).get(EMBED_KEY)
        elif suffix in _MP4_EXTS:
            raw = _read_mp4_payload(path)
        else:
            return None
        if not raw:
            return None
        env = json.loads(raw)
        if isinstance(env, dict) and isinstance(env.get("request"), dict):
            return env
        logger.warning("出处形状不对（%s）：缺 request 字典", path)
        return None
    except Exception as exc:
        logger.warning("出处读不回来（%s）：%s", path, exc)
        return None