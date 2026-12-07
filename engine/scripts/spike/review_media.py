"""人眼复核产物：出一套图/视频并合成对照图（判据不在这里，判据在 m6/m7 harness）。

用途：数值报告（MiB / 判据布尔）看不出画面是否合理，这里把产物摆出来给人看。
每条视频只生成一次（不留复现腿），所以比 harness 快一半以上。

用法：
  python scripts/spike/review_media.py --videos=1     # 出 i2v / fl2v / tae2x 三条视频
  python scripts/spike/review_media.py --sheet=1      # 把 REVIEW_* 静帧 + 视频首中尾帧拼一张对照图

产物：reports/samples/REVIEW_*.mp4|png 与 reports/samples/REVIEW_sheet.png
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "harness"))
from m7_video_smoke import FL2VA_DEFAULT, read_mp4_frames  # noqa: E402  同一套帧解码口径
from neolab.engine.api import EngineAPI  # noqa: E402

SAMPLES = ROOT / "reports" / "samples"
PROMPTS = [l.strip() for l in (ROOT / "data" / "prompts.txt").read_text(encoding="utf-8-sig")
           .splitlines() if l.strip() and not l.strip().startswith("#")]
REF_A, REF_B = "data/ref_style_a.png", "data/ref_style_b.png"

# 每条腿 = (out_prefix, 附加字段)；只生成一次，不复现、不跑无锚点腿
VIDEO_LEGS = (
    ("REVIEW_h3_i2v", {"first_frame": REF_A}),
    ("REVIEW_h3_fl2v", {"first_frame": REF_A, "last_frame": REF_B}),
    ("REVIEW_h3_tae2x", {"first_frame": REF_A, "tae": True, "upscale": 2.0}),
)


def make_videos(steps=8, frames=22, width=480, height=256, seed=0, audio=True):
    api = EngineAPI(device="cuda", out_root=SAMPLES)
    for prefix, extra in VIDEO_LEGS:
        payload = {"prompt": PROMPTS[2], "family": "minimax_h3", "width": width,
                   "height": height, "frames": frames, "steps": steps, "seed": seed,
                   "quant": "int8", "audio": audio, "check_determinism": False,
                   "out_prefix": prefix, **extra}
        if extra.get("first_frame") or extra.get("last_frame"):
            # 锚点条件行只在 fl2va 权重里训练过；不显式指定会选到 ref2va 被 capability 挡掉
            payload["models"] = {"dit": FL2VA_DEFAULT}
        res = api.run_video(payload)
        m = res["metrics"]
        v = m["video"]
        print(f"[{prefix}] mp4={m['mp4_bytes'] / 1024:.0f}KiB motion={v['motion']:.3f} "
              f"rms={v.get('audio_rms', 0):.4f} {m['mp4']}", flush=True)


def _cell(img, label, size=320):
    img = img.convert("RGB")
    scale = min(size / img.width, size / img.height)
    img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))),
                     Image.LANCZOS)
    canvas = Image.new("RGB", (size, size + 18), (18, 18, 18))
    canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2 + 18))
    ImageDraw.Draw(canvas).text((4, 4), label[:44], fill=(230, 230, 230))
    return canvas


def make_sheet(size=320, cols=4):
    """静帧 + 每条视频的首/中/尾帧，按 4 列拼图；标签带来源文件名，便于对照 sidecar。"""
    cells = []
    for p in sorted(SAMPLES.glob("REVIEW_*.png")):
        if p.name == "REVIEW_sheet.png":
            continue
        with Image.open(p) as im:
            cells.append(_cell(im.copy(), p.stem.replace("REVIEW_", ""), size))
    for p in sorted(SAMPLES.glob("REVIEW_*.mp4")):
        fr = read_mp4_frames(p)
        n = len(fr)
        for tag, idx in (("first", 0), ("mid", n // 2), ("last", n - 1)):
            cells.append(_cell(Image.fromarray(fr[idx]),
                               f"{p.stem.replace('REVIEW_', '')} {tag}#{idx}", size))
    rows = (len(cells) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * size, rows * (size + 18)), (10, 10, 10))
    for i, c in enumerate(cells):
        sheet.paste(c, ((i % cols) * size, (i // cols) * (size + 18)))
    out = SAMPLES / "REVIEW_sheet.png"
    sheet.save(out)
    print(f"[sheet] {len(cells)} 格 -> {out}")


if __name__ == "__main__":
    args = dict(a.split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    if args.get("--videos") == "1":
        make_videos()
    if args.get("--sheet") == "1":
        make_sheet()
