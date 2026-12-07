"""产物根只认媒体（M9k）：旁车与计时账本不进清单、不进计数、不进归类。

钉的是「产物页看到的是成片，不是一排打不开的卡」那一条口径：
  1) `MEDIA_ONLY_ROOTS` = 云端 + 产物 —— 整根一刀切，不走「同名旁车」那条判断；
  2) 清单 / 目录卡计数 / 归类 chip 三处共用 `asset_files`，一处口径三处一起走；
  3) 素材库根照旧：用户自己铺的纯文本是素材，媒体带的同名旁车才藏；
  4) 缩略图缓存键含尺寸 —— 键里没尺寸时先到先得，前端要多大都没用。
"""
import base64
from pathlib import Path

import pytest

from neostudio import media, paths

# 1x1 白像素 PNG：清单侧只吃文件头，测试不依赖 Pillow 出图
PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


@pytest.fixture(autouse=True)
def tmp_data_root(tmp_path, monkeypatch):
    """数据根钉进 tmp：产物根与素材库根都在这下面，跑测不碰真实数据。"""
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path / "data"))
    paths.reset_path_cache()
    yield tmp_path
    paths.reset_path_cache()


def _write(path: Path, text: str = "{}") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(PNG_1PX)
    return path


def test_media_only_roots_are_cloud_and_output():
    assert media.MEDIA_ONLY_ROOTS == frozenset({"cloud", "output"})


def test_output_root_lists_media_only():
    """产物根：成片进清单，同名旁车 `.json`、计时账本 `.jsonl`、提示词 `.txt` 全不进。"""
    root = paths.out_root()
    _png(root / "engine_z_image_20261204_162000_61148.png")
    _write(root / "engine_z_image_20261204_162000_61148.json")
    _write(root / "timings.jsonl", "{}\n{}\n")
    _write(root / "prompt.txt", "a cat")
    _write(root / "readme.md", "# 用户自己写的说明 —— 产物根不认它")

    payload = media.list_dir(root, "output", "", 60, 0)
    names = {item["name"] for item in payload["items"]}
    assert names == {"engine_z_image_20261204_162000_61148.png"}, names
    assert payload["total"] == 1
    assert payload["items"][0]["kind"] == "image"


def test_gallery_root_keeps_plain_text_and_hides_sidecar():
    """素材库根口径不动：媒体带的同名旁车藏，用户自己铺的纯文本照旧是素材。"""
    root = paths.gallery_dir()
    _png(root / "cat.png")
    _write(root / "cat.txt", "a cat")          # 同名旁车 → 藏
    _write(root / "notes.txt", "便签")          # 无同名媒体 → 留
    _write(root / "plan.md", "# 计划")

    names = {p.name for p in media.asset_files(root, "gallery")}
    assert names == {"notes.txt", "plan.md", "cat.png"}, names


def test_output_subdirectory_count_is_media_only():
    """目录卡的「N 项」数的是媒体：产物根一层里 1 张图 + 2 个旁车 = 1 项。"""
    root = paths.out_root()
    sub = root / "run-01"
    _png(sub / "a.png")
    _write(sub / "a.json")
    _write(sub / "timings.jsonl")
    stats = media.dir_stats(root, sub, "output")
    assert stats["count"] == 1
    assert stats["cover"] == "output/run-01/a.png"


def test_kind_scan_counts_no_text_in_output_root():
    """归类 chip 与清单同一口径：产物根的 text 计数为 0（点进去是空页的 chip 是坑）。"""
    root = paths.out_root()
    _png(root / "a.png")
    _write(root / "a.json")
    _write(root / "timings.jsonl")
    paths.gallery_dir().mkdir(parents=True, exist_ok=True)
    _write(paths.gallery_dir() / "note.txt", "文本素材在素材库根里照旧算一条")

    counts, items, scanned = media.kind_scan("output")
    assert counts == {"image": 1, "video": 0, "audio": 0, "text": 0}, counts
    assert scanned == 1 and items[0]["kind"] == "image"

    mat_counts, _mat_items, _n = media.kind_scan("material")
    assert mat_counts["text"] == 1, "素材库根里用户自己铺的文本照旧是一条素材"


def test_thumb_cache_key_carries_size():
    """缓存键含尺寸：键里没尺寸时先到先得，320 那份会把后面每一档都答成 320。"""
    target = _png(paths.gallery_dir() / "a.png")
    st = target.stat()
    key_small = media._thumb_key("gallery", "a.png", st, 320)
    key_big = media._thumb_key("gallery", "a.png", st, 576)
    assert key_small != key_big
    assert media._thumb_key("gallery", "a.png", st, 576) == key_big, "同尺寸同键（命中缓存）"


def test_make_thumb_honours_requested_size(tmp_path):
    """要 576 就给 576 那一份：卡面按实宽取尺寸，后端不能只发 320。"""
    Image = pytest.importorskip("PIL.Image", reason="缩略图这一发要 Pillow")
    from PIL import Image as ImageMod

    target = paths.gallery_dir() / "big.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    ImageMod.new("RGB", (1600, 1200), "white").save(target)

    made = media.make_thumb("gallery", target, "big.png", 576)
    with Image.open(made) as out:
        assert max(out.size) <= 576 and max(out.size) > 320, out.size
    # 同一发文件要更小档 → 另落一份缓存（键里有尺寸），不把 576 那份当 320 交出去
    small = media.make_thumb("gallery", target, "big.png", 320)
    assert small != made
    with Image.open(small) as out:
        assert max(out.size) <= 320, out.size
