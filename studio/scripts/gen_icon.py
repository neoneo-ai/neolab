"""生成 Tauri 打包用的应用图标（纯 stdlib，无 PIL 依赖）。

产出 desktop/src-tauri/icons/icon.ico（16/24/32/48/64/128/256 七档 BMP 条目）
与 icons/icon.png（256x256，Linux 侧用）。
"""
import struct
import sys
import zlib
from pathlib import Path

ICONS = Path(__file__).resolve().parents[1] / "desktop" / "src-tauri" / "icons"
SIZES = [16, 24, 32, 48, 64, 128, 256]


def rounded_sdf(fx: float, fy: float, inset: float, radius: float) -> float:
    """圆角矩形到边界的距离（负数 = 内部）。"""
    x = abs(fx - 0.5) - (0.5 - inset - radius)
    y = abs(fy - 0.5) - (0.5 - inset - radius)
    ox = max(x, 0.0)
    oy = max(y, 0.0)
    return (ox * ox + oy * oy) ** 0.5 + min(max(x, y), 0.0) - radius


def render(size: int) -> bytes:
    """超采样 4x 画圆角方块 + 对角渐变 + 斜切高光，降采样出抗锯齿边缘。"""
    ss = size * 4
    acc_a = (0x7A, 0xA2, 0xFF)
    acc_b = (0x4C, 0x6F, 0xE0)
    out = bytearray()
    for py in range(size):
        for px in range(size):
            r = g = b = a = 0
            for sy in range(4):
                for sx in range(4):
                    fx = (px * 4 + sx + 0.5) / ss
                    fy = (py * 4 + sy + 0.5) / ss
                    d = rounded_sdf(fx, fy, 0.10, 0.20)
                    cov = max(0.0, min(1.0, 0.5 - d * size))
                    if cov <= 0.0:
                        continue
                    t = (fx + fy) / 2.0
                    band = 1.0 if (fx - fy) > 0.28 else 0.0
                    cr = acc_a[0] + (acc_b[0] - acc_a[0]) * t
                    cg = acc_a[1] + (acc_b[1] - acc_a[1]) * t
                    cb = acc_a[2] + (acc_b[2] - acc_a[2]) * t
                    if band:
                        cr, cg, cb = cr + 42, cg + 46, cb + 30
                    r += min(255, cr) * cov
                    g += min(255, cg) * cov
                    b += min(255, cb) * cov
                    a += 255 * cov
            unit = 16.0
            out.extend((
                min(255, int(r / unit)),
                min(255, int(g / unit)),
                min(255, int(b / unit)),
                min(255, int(a / unit)),
            ))

    return bytes(out)


def ico_entry(size: int, pixels: bytes) -> bytes:
    """BITMAPINFOHEADER（biHeight = 2*size，含 AND 掩码）+ BGRA 自底向上 + 1bpp 掩码。

    字段宽度照 BITMAPINFOHEADER：biPlanes 与 biBitCount 各是 WORD，其余 LONG。
    这里曾把 biPlanes 按 I 打包，把 biBitCount 挤成 0、biCompression 变 32（BI_BITFIELDS）——
    文件本身合法，`CreateIconFromResourceEx` 只认 1/4/8/24/32，于是 exe 里的图标资源
    `LoadImageW` 直接返回 NULL 且不带错误码，Tauri 那句
    「failed to load the default window icon from the application icon resource」就是这么来的。
    """
    row_mask = ((size + 31) // 32) * 4
    header = struct.pack(
        "<IIIHHIIIIII",
        40, size, size * 2, 1, 32, 0, 0, 0, 0, 0, 0,
    )
    body = bytearray()
    for y in range(size - 1, -1, -1):  # 自底向上
        body += pixels[y * size * 4:(y + 1) * size * 4]
    body += bytes(size * row_mask)  # AND 掩码全 0：用 BGRA 的 alpha 通道
    return header + bytes(body)


def png_bytes(size: int, pixels: bytes) -> bytes:
    raw = b"".join(b"\x00" + pixels[y * size * 4:(y + 1) * size * 4] for y in range(size))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9))
            + chunk(b"IEND", b""))


def build_ico(entries) -> bytes:
    count = len(entries)
    header = struct.pack("<HHH", 0, 1, count)
    directory = b""
    payload = b""
    offset = 6 + 16 * count
    for size, data in entries:
        dim = 0 if size >= 256 else size
        directory += struct.pack(
            "<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset
        )
        payload += data
        offset += len(data)
    return header + directory + payload


def main() -> int:
    ICONS.mkdir(parents=True, exist_ok=True)
    entries = [(s, ico_entry(s, render(s))) for s in SIZES]
    ico = build_ico(entries)
    (ICONS / "icon.ico").write_bytes(ico)
    (ICONS / "icon.png").write_bytes(png_bytes(256, render(256)))
    (ICONS / "32x32.png").write_bytes(png_bytes(32, render(32)))
    print(f"icon.ico {len(ico)} bytes · sizes={SIZES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
