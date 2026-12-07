"""M9h 旁车与缓存口径判据：素材计数数的是**素材**，不是媒体带的旁车与缓存。

钉住的事：
1. 本机根：同目录同 stem 有媒体文件的文本是**旁车**（提示词 `.txt`、任务记录 `.json`），
   不进清单、不进目录卡计数、不进归类计数；用户自己铺的独立文本照收。
2. 云端根：只认媒体扩展名 —— 盘上那批 `.txt` 提示词镜像与 `.json` 索引缓存不是素材。
3. 云端归类计数与条目走**已落盘的目录索引**：盘上 `.thumb/` 与取用过的残骸不是素材。
4. 目录卡带回封面自己的像素（`cover_w` / `cover_h`）：前端从此按封面比例占位；
   云端索引不带像素，给 0 让前端回落占位档。
"""
import json

from neostudio import cloud, fsutil, media, paths


def _data(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_STUDIO_DATA", str(tmp_path))
    paths.reset_path_cache()
    paths.ensure_dirs()
    cloud.reset_cloud_state()
    media._CLOUD_KIND_CACHE.clear()
    return tmp_path


def _png(path, size=(24, 16)):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (10, 120, 200)).save(path, "PNG")


def _cloud_index(name: str = "A", items: list | None = None) -> None:
    """把云端主索引与目录索引落到本地缓存（与真云端同步来的落点逐位一致）。"""
    items = items if items is not None else [
        {"filename": "sky.png", "type": "image", "mtime": 1_700_000_000, "size": 120,
         "thumbnail": "thumbnails/A/sky.jpg"},
        {"filename": "sky.txt", "type": "text", "mtime": 1_700_000_001, "size": 30},
    ]
    rev = "2026-01-01T00:00:00Z"
    fsutil.write_json_atomic(cloud.dir_index_path(name), {"name": name, "rev": rev, "items": items})
    covers = [{"filename": item["filename"], "thumbnail": item["thumbnail"]}
              for item in items if item.get("thumbnail")]
    fsutil.write_json_atomic(cloud.index_cache_path(), {
        "directories": {name: {"count": len(items), "index": f"{name}/index.json",
                               "rev": rev, "covers": covers}}})


def test_sidecar_text_is_not_an_asset(tmp_path, monkeypatch):
    """`a.png` + `a.txt` 是一件东西：清单与计数只有一条，独立文本照收。"""
    _data(tmp_path, monkeypatch)
    gallery = paths.gallery_dir()
    _png(gallery / "a.png", (40, 80))
    (gallery / "a.txt").write_text("a.png 的提示词", encoding="utf-8")
    (gallery / "note.txt").write_text("用户自己写的一段文字", encoding="utf-8")

    page = media.list_dir(gallery, "gallery", "", 100, 0)
    assert sorted(item["name"] for item in page["items"]) == ["a.png", "note.txt"]
    assert page["total"] == 2 and page["dirs"] == []

    assert media.dir_stats(gallery, gallery, "gallery")["count"] == 2

    counts, _items, scanned = media.kind_scan("material", "")
    assert counts["image"] == 1 and counts["text"] == 1     # 旁车不进，独立文本照收
    assert scanned == 2


def test_sidecar_json_task_record_not_an_asset(tmp_path, monkeypatch):
    """产物根的任务记录（`<id>.json` 配 `<id>.png`）是旁车：产物卡数的是图，不是 json。"""
    _data(tmp_path, monkeypatch)
    out = paths.out_root()
    _png(out / "task-1.png", (30, 40))
    (out / "task-1.json").write_text(json.dumps({"id": "task-1"}), encoding="utf-8")

    assert media.dir_stats(out, out, "output")["count"] == 1
    assert media.root_stats("output")["count"] == 1

    counts, _items, _scanned = media.kind_scan("output", "")
    assert counts == {"image": 1, "video": 0, "audio": 0, "text": 0}


def test_cloud_root_counts_media_only(tmp_path, monkeypatch):
    """云端根只认媒体：提示词镜像 `.txt` 与索引缓存 `.json` 都不是素材。"""
    _data(tmp_path, monkeypatch)
    cache = cloud.dir_cache_dir("A")
    _png(cache / "sky.png", (20, 30))
    (cache / "sky.txt").write_text("sky.png 的提示词", encoding="utf-8")
    (cache / "clip.mp4").write_bytes(b"0" * 40)
    fsutil.write_json_atomic(cloud.dir_index_path("A"), {"name": "A", "items": []})

    stats = media.root_stats("cloud")
    assert stats["count"] == 2

    # 清单那一层：`A/` 里两条媒体，提示词旁车与目录索引都不进
    page = media.list_dir(cloud.cloud_dir(), "cloud", "A", 100, 0)
    names = sorted(item["name"] for item in page["items"])
    assert page["total"] == 2 and names == ["A/clip.mp4", "A/sky.png"]
    assert not any(name.endswith((".txt", ".json")) for name in names)


def test_cloud_kind_counts_from_index_not_disk(tmp_path, monkeypatch):
    """云端归类计数走索引：盘上 `.thumb/` 缩略图缓存与取用过的残骸一条都不算。"""
    _data(tmp_path, monkeypatch)
    # 盘上残骸：缩略图缓存 3 张 + 取用过的原文件 1 张（都不进计数）
    for i in range(3):
        _png(cloud.thumb_cache_dir() / f"t{i}.jpg", (20, 30))
    _png(cloud.dir_cache_dir("A") / "sky.png", (20, 30))
    _cloud_index("A", [
        {"filename": "sky.png", "type": "image", "mtime": 1_700_000_000, "size": 120,
         "thumbnail": "thumbnails/A/sky.jpg"},
        {"filename": "clip.mp4", "type": "video", "mtime": 1_700_000_002, "size": 900,
         "thumbnail": "thumbnails/A/clip.jpg"},
        {"filename": "sky.txt", "type": "text", "mtime": 1_700_000_001, "size": 30},
    ])

    counts, items, scanned = media.kind_scan("material", "image")
    assert counts["image"] == 1 and counts["video"] == 1 and counts["text"] == 0
    assert scanned == 1 and [item["id"] for item in items] == ["cloud/A/sky.png"]
    assert all(".thumb" not in item["id"] for item in items)


def test_dir_cover_reports_its_own_pixels(tmp_path, monkeypatch):
    """目录卡带回封面自己的像素：本机给真尺寸，云端索引给不出就不带（前端回落占位档）。"""
    _data(tmp_path, monkeypatch)
    _png(paths.gallery_dir() / "cover.png", (40, 80))
    _cloud_index("A")

    stats = media.dir_stats(paths.gallery_dir(), paths.gallery_dir(), "gallery")
    assert stats["cover_w"] == 40 and stats["cover_h"] == 80

    root = media.root_stats("gallery")
    assert root["cover_w"] == 40 and root["cover_h"] == 80

    card = media._dir_card("gallery", "素材库", ["本机"], "tok")
    assert card["cover_w"] == 40 and card["cover_h"] == 80

    cloud_card = media.cloud_dir_cards("tok")[0]
    assert cloud_card["cover_url"] and not cloud_card.get("cover_w")