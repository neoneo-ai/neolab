"""`list_models` 的进程内 memo 与量化形态落盘（桌面端「卡片弹窗初始化很慢」的判据）。

背景（实测数字）：签名缓存只粘正判定，负判定每次重判 → 真机 `F:\\models` 里 51 发
「家族清单认不出」的 DiT 每次清单都要重读 header（一发 0.6~0.7 秒 ≈ 三十秒），
Neo-Studio 的模型面板与首页卡片弹窗每次都付这一笔。

memo 的边界必须逐条钉住（`docs/engine_api.md` 的"刷新口径"三条坑不许被缓存吃掉）：
同指纹不重判，指纹一变（新权重落盘 / 清过签名缓存 / 注册新家族 / 换模型根）立刻重判。
本文件不碰 GPU、不写真权重：`scan` / `header_shapes` / `detect_quant_form` 全部换成计数器。
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from neolab.core import registry
from neolab.families.base import FAMILIES
from neolab.errors import EngineError

READS = {"header": 0, "qform": 0}


def _fresh_cache(tmp_path, name="cache.json"):
    """把签名缓存指到 tmp，并清掉进程内两份缓存（memo 与量化形态表）。"""
    registry.FAMILY_CACHE = tmp_path / name
    registry._MODELS_MEMO.clear()
    registry._quant_form_cache.clear()
    for k in READS:
        READS[k] = 0


def _fake_scan(entries):
    def scan(root=None):
        return list(entries)
    return scan


def _instrument(monkeypatch, shapes=None):
    """把逐发 header 判定换成计数器：读几次、判成什么都看得见（不碰真文件）。"""
    def fake_header_shapes(path):
        READS["header"] += 1
        return dict(shapes if shapes is not None
                    else {"blocks.0.attn.to_out.0.weight": (768, 768)})
    def fake_detect_quant_form(path):
        READS["qform"] += 1
        return "int8_convrot"
    monkeypatch.setattr(registry, "header_shapes", fake_header_shapes)
    monkeypatch.setattr(registry, "detect_quant_form", fake_detect_quant_form)


def _weight(root, rel, body=b"x" * 4096):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(body)
    return str(p)


def _rows(paths, role="dit"):
    return [{"family": role, "path": p, "format_hint": "int8", "size_gb": 4.0} for p in paths]


def _touch(path):
    """把文件 mtime 往前推：指纹立刻变（等价于"原地重写过这发权重"）。"""
    stamp = time.time() + 5
    os.utime(path, ns=(int(stamp * 1e9), int(stamp * 1e9)))


def test_list_models_memo_skips_second_scan(tmp_path, monkeypatch):
    """同指纹第二次调用：不读一发 header，行逐位相同（桌面端连开弹窗的常态）。"""
    _fresh_cache(tmp_path)
    a = _weight(tmp_path / "models", "diffusion_models/a.safetensors")
    monkeypatch.setattr(registry, "scan", _fake_scan(_rows([a])))
    _instrument(monkeypatch)
    first = registry.list_models(tmp_path / "models")
    reads_first = READS["header"]
    second = registry.list_models(tmp_path / "models")
    assert reads_first >= 1 and READS["header"] == reads_first, "第二次不该再读 header"
    assert second == first, "memo 回的行与首扫逐位相同"
    assert all(r["quant_form"] == "int8_convrot" for r in second), "形态照旧在行里"


def test_list_models_returns_copies(tmp_path, monkeypatch):
    """交出去的是拷贝：调用侧就地改字段（Neo-Studio 的规则合并）不许污染缓存。"""
    _fresh_cache(tmp_path)
    a = _weight(tmp_path / "models", "diffusion_models/a.safetensors")
    monkeypatch.setattr(registry, "scan", _fake_scan(_rows([a])))
    _instrument(monkeypatch)
    rows = registry.list_models(tmp_path / "models")
    rows[0]["family"] = "改过的"
    rows[0]["engine_family"] = "改过的"
    again = registry.list_models(tmp_path / "models")
    assert "family" not in again[0], "缓存行里不许被写进调用侧的字段"
    assert again[0]["engine_family"] != "改过的"


def test_list_models_memo_rescans_on_new_weight(tmp_path, monkeypatch):
    """新权重落盘 = 指纹变：立刻重判（"往模型目录丢一发就要看得见"，不许等重启）。"""
    _fresh_cache(tmp_path)
    root = tmp_path / "models"
    a = _weight(root, "diffusion_models/a.safetensors")
    entries = _rows([a])
    monkeypatch.setattr(registry, "scan", _fake_scan(entries))
    _instrument(monkeypatch)
    assert len(registry.list_models(root)) == 1
    b = _weight(root, "diffusion_models/b.safetensors")
    entries.append(_rows([b])[0])
    rows = registry.list_models(root)
    assert len(rows) == 2, "新落盘的那一发要在清单里"
    assert READS["header"] >= 2, "指纹变了就要重判"


def test_list_models_memo_rescans_on_mtime_change(tmp_path, monkeypatch):
    """原地改过的文件（同长度）也要重判：指纹吃的是 mtime_ns，不只是文件名与体积。"""
    _fresh_cache(tmp_path)
    root = tmp_path / "models"
    a = _weight(root, "diffusion_models/a.safetensors")
    monkeypatch.setattr(registry, "scan", _fake_scan(_rows([a])))
    _instrument(monkeypatch)
    registry.list_models(root)
    reads_first = READS["header"]
    registry.list_models(root)
    assert READS["header"] == reads_first
    stamp = time.time() + 5
    os.utime(a, ns=(int(stamp * 1e9), int(stamp * 1e9)))
    registry.list_models(root)
    assert READS["header"] > reads_first, "mtime 变了就要重判"


def test_list_models_memo_rescans_when_cache_cleared(tmp_path, monkeypatch):
    """签名缓存被清（文件被删/被写）= 指纹变：负判定照旧重判（刷新口径三条坑）。"""
    _fresh_cache(tmp_path)
    root = tmp_path / "models"
    a = _weight(root, "diffusion_models/a.safetensors")
    monkeypatch.setattr(registry, "scan", _fake_scan(_rows([a])))
    _instrument(monkeypatch)
    first = registry.list_models(root)
    assert first[0]["engine_family"].startswith("unsupported("), "无匹配家族 = 负判定"
    registry.FAMILY_CACHE.unlink()
    rows = registry.list_models(root)
    assert rows[0]["engine_family"].startswith("unsupported(")
    assert READS["header"] >= 2, "清了缓存就要重判（负判定永远不粘）"


def test_list_models_memo_rescans_on_new_family(tmp_path, monkeypatch):
    """注册新家族 = 指纹变：上一发的负判定要被重判掉（真机 Z-Image 落地那一坑）。"""
    _fresh_cache(tmp_path)
    root = tmp_path / "models"
    a = _weight(root, "diffusion_models/a.safetensors")
    monkeypatch.setattr(registry, "scan", _fake_scan(_rows([a])))
    _instrument(monkeypatch)
    assert registry.list_models(root)[0]["engine_family"].startswith("unsupported(")
    before = READS["header"]
    FAMILIES["__memo_probe__"] = FAMILIES[next(iter(FAMILIES))]
    try:
        rows = registry.list_models(root)
        assert READS["header"] > before, "家族集变了就要重判"
        assert rows[0]["engine_family"].startswith("unsupported(")
    finally:
        FAMILIES.pop("__memo_probe__", None)


def test_quant_form_persisted_across_processes(tmp_path, monkeypatch):
    """量化形态落进签名缓存（`qform:`）：换进程首扫不再重读那一发 header。"""
    _fresh_cache(tmp_path)
    root = tmp_path / "models"
    a = _weight(root, "diffusion_models/a.safetensors")
    monkeypatch.setattr(registry, "scan", _fake_scan(_rows([a])))
    _instrument(monkeypatch)
    rows = registry.list_models(root)
    assert rows[0]["quant_form"] == "int8_convrot"
    assert f"qform:{a}" in registry._load_cache(), "形态要落进签名缓存（跨进程复用）"

    # 换进程 = 进程内那张表空了；动一下这发文件的 mtime → 指纹变 → 真重扫一发，
    # 但形态从签名缓存里读，不再读 header（落过盘 = 跨进程复用）
    registry._quant_form_cache.clear()
    _touch(a)
    qform_reads = READS["qform"]
    rows2 = registry.list_models(root)
    assert rows2[0]["quant_form"] == "int8_convrot"
    assert READS["qform"] == qform_reads, "落过盘的形态不该再读一次 header"


def test_quant_form_unreadable_not_cached(tmp_path, monkeypatch):
    """读不动 = 空串**不落盘**：落盘就把"读不到"粘成事实，重扫口径要能再判。"""
    _fresh_cache(tmp_path)
    root = tmp_path / "models"
    a = _weight(root, "diffusion_models/a.safetensors")
    monkeypatch.setattr(registry, "scan", _fake_scan(_rows([a])))
    _instrument(monkeypatch)

    def broken(path):
        raise EngineError("quant_unreadable", "容器读不动")
    monkeypatch.setattr(registry, "detect_quant_form", broken)
    rows = registry.list_models(root)
    assert rows[0]["quant_form"] == ""
    assert not any(k.startswith("qform:") for k in registry._load_cache())
    registry._quant_form_cache.clear()
    _touch(a)
    monkeypatch.setattr(registry, "detect_quant_form", lambda p: "nvfp4")
    assert registry.list_models(root)[0]["quant_form"] == "nvfp4"


def test_list_models_detect_flag_not_shared(tmp_path, monkeypatch):
    """`detect=False`（不判家族）与 `detect=True` 不共用一份缓存行。"""
    _fresh_cache(tmp_path)
    root = tmp_path / "models"
    a = _weight(root, "diffusion_models/a.safetensors")
    monkeypatch.setattr(registry, "scan", _fake_scan(_rows([a])))
    _instrument(monkeypatch)
    plain = registry.list_models(root, detect=False)
    judged = registry.list_models(root, detect=True)
    assert plain[0]["engine_family"] == "n/a"
    assert judged[0]["engine_family"].startswith("unsupported(")
    assert registry.list_models(root, detect=False)[0]["engine_family"] == "n/a"


def test_list_models_vdn_dirs_gated_on_model_spec(tmp_path, monkeypatch):
    """vdn/ 直挂目录只认带 model_spec.json 的 stage：误落的权重 bundle 不是 stage
    （真机 edge-int8-convrot 是 21GB bundle，上清单 = 把用户引向装载期显式拒；
    真 stage-dmd-step-250 才是唯一候选）。隐藏目录照旧不进。"""
    _fresh_cache(tmp_path)
    root = tmp_path / "models"
    a = _weight(root, "diffusion_models/a.safetensors")
    monkeypatch.setattr(registry, "scan", _fake_scan(_rows([a])))
    _instrument(monkeypatch)
    good = root / "vdn" / "stage-dmd-step-250"
    good.mkdir(parents=True)
    (good / "model_spec.json").write_text("{}")
    stray = root / "vdn" / "edge-int8-convrot"
    stray.mkdir(parents=True)
    (stray / "bundle.json").write_text("{}")
    hidden = root / "vdn" / ".cache"
    hidden.mkdir(parents=True)
    stages = [r["name"] for r in registry.list_models(root) if r["role"] == "vdn_stage"]
    assert stages == ["stage-dmd-step-250"]


def test_scan_helpers_do_not_raise(tmp_path):
    """指纹函数不许抛：文件消失（stat 失败）与缓存不存在都要给出确定指纹。"""
    root = tmp_path / "models"
    registry.FAMILY_CACHE = tmp_path / "nope" / "cache.json"
    a = _weight(root, "diffusion_models/a.safetensors")
    Path(a).unlink()
    assert registry._files_stamp([a])[1] == 0
    assert registry._files_stamp([{"path": a}])[1] == 0, "scan 条目（dict）也要吃"
    assert registry._cache_stamp()[0] == 0
    assert len(registry._families_stamp()) == 2

