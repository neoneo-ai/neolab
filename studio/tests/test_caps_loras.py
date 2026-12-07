"""M14 能力闸门：编辑页那三发 LoRA（扩图 / 换头 / 换身）的探测与自述。

钉的口径（docs/migration-plan.md 的 M14 一节）：
  1) LoRA 预设表逐字照源端三张 preset 技能 config.json 的 `loras` —— 路径写错一个字符，
     探测就永远 False，扩图/换头/换身整发不出控件，最难查的那种错；
  2) 探测只读 `<模型根>/loras/` 的磁盘，不发网络请求：在不在就是 available，
     `abs_path` 只在文件真在盘上时给（引擎吃绝对路径，给一条不存在的路径就是吃一次显式拒）；
  3) `features.outpaint` 跟着扩图那颗 LoRA 翻 —— 引擎的 `lora` 能力位是另一枚，两枚都要真
     才出控件（前端闸门 AND 这两枚）；
  4) 缺文件要在 notes 里点名缺的是哪几颗、该放进哪；引擎未就绪那一条分支同样带 loras。
跑法：python -m pytest tests/test_caps_loras.py
"""
from neostudio import caps, paths

MANIFEST = {
    "version": "1.1",
    "families": {
        "qwen21": {"display": "Qwen 2.1", "media": "image",
                   "capabilities": {"t2i": True, "edit_multi_ref": True, "lora": True}},
    },
    "ref_limits": {},
}


def _root(tmp_path, monkeypatch):
    """模型根钉进 tmp：探测读的就是这一棵，跑测不碰真实 F:。"""
    root = tmp_path / "models"
    monkeypatch.setenv("NEO_MODEL_ROOT", str(root))
    paths.reset_path_cache()
    return root


def _put(root, rel):
    target = root / "loras" / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"safetensors\x00")
    return target


def test_preset_paths_match_the_source_presets():
    """预设表逐字照源端：这三条路径是探测的全部依据，写错一个字符就永远 False。"""
    by_id = {p["id"]: p for p in caps.LORA_PRESETS}
    assert by_id["outpaint"]["path"] == "QwenImage2.1/qwen-image-2.1-outpaint-v2.safetensors"
    assert by_id["head_swap"]["path"] == "QwenImage2.1/Qwen21-换头bfs_head_v1.1_qwen_2.1.safetensors"
    assert by_id["body_swap"]["path"] == "QwenImage2.1/Qwen21-换身bfs_body_swap_v1.0_qwen_2.1.safetensors"
    # 源端三张 config 的 strength 都是 1；强度改了出图就不像源端那一发
    assert all(p["strength"] == 1.0 for p in caps.LORA_PRESETS)
    # 模式键与前端模式表同名：前端按 caps.loras[mode] 取 LoRA，两边名字必须对得上
    assert [p["mode"] for p in caps.LORA_PRESETS] == ["outpaint", "head_swap", "body_swap"]


def test_probe_missing_root_all_unavailable(tmp_path, monkeypatch):
    _root(tmp_path, monkeypatch)   # 目录根本不建：模型根没挂
    probed = caps.probe_loras(paths.model_root())
    assert set(probed) == {"outpaint", "head_swap", "body_swap"}
    for entry in probed.values():
        assert entry["available"] is False
        assert entry["abs_path"] == "", "文件不在盘上就不给绝对路径：引擎吃了就是显式拒"


def test_probe_per_file(tmp_path, monkeypatch):
    root = _root(tmp_path, monkeypatch)
    out = _put(root, "QwenImage2.1/qwen-image-2.1-outpaint-v2.safetensors")
    probed = caps.probe_loras(paths.model_root())
    assert probed["outpaint"]["available"] is True
    assert probed["outpaint"]["abs_path"] == str(out)
    assert probed["head_swap"]["available"] is False
    assert probed["body_swap"]["available"] is False


def test_features_outpaint_follows_the_lora(tmp_path, monkeypatch):
    """features.outpaint 就是扩图那颗 LoRA 在不在：换头那颗翻不动它。"""
    root = _root(tmp_path, monkeypatch)
    built = caps.build(MANIFEST, llm_ready=True)
    assert built["features"]["outpaint"] is False
    assert built["loras"]["outpaint"]["available"] is False

    _put(root, "QwenImage2.1/Qwen21-换头bfs_head_v1.1_qwen_2.1.safetensors")
    built = caps.build(MANIFEST, llm_ready=True)
    assert built["features"]["outpaint"] is False, "换头 LoRA 翻不出扩图这一发"
    assert built["loras"]["head_swap"]["available"] is True

    _put(root, "QwenImage2.1/qwen-image-2.1-outpaint-v2.safetensors")
    built = caps.build(MANIFEST, llm_ready=True)
    assert built["features"]["outpaint"] is True
    assert built["version"] == caps.CAPS_VERSION


def test_notes_name_the_missing_files(tmp_path, monkeypatch):
    _root(tmp_path, monkeypatch)
    notes = caps.build(MANIFEST, llm_ready=True)["notes"]
    named = [n for n in notes if "qwen-image-2.1-outpaint-v2.safetensors" in n]
    assert named, "缺 LoRA 文件却不点名缺哪颗：用户只能瞎猜"
    assert "换头" in named[0] and "换身" in named[0]
    assert "loras" in named[0], "自述要写清该放进哪一棵目录"

    root = paths.model_root()
    for preset in caps.LORA_PRESETS:
        _put(root, preset["path"])
    notes = caps.build(MANIFEST, llm_ready=True)["notes"]
    assert not [n for n in notes if "qwen-image-2.1-outpaint-v2.safetensors" in n], "齐了还报缺"


def test_notes_name_engine_lora_capability(tmp_path, monkeypatch):
    """家族没验收 LoRA 注入：notes 点名这一发，且说的是三发（不是源端四发口径）。"""
    root = _root(tmp_path, monkeypatch)
    for preset in caps.LORA_PRESETS:
        _put(root, preset["path"])
    no_lora = {"families": {"qwen21": {"display": "Q", "media": "image",
                                       "capabilities": {"t2i": True, "edit_multi_ref": True}}}}
    notes = caps.build(no_lora, llm_ready=True)["notes"]
    assert any("未验收 LoRA 注入能力" in n and "三发" in n for n in notes)


def test_engine_offline_still_reports_loras(tmp_path, monkeypatch):
    """引擎未就绪那一条分支同样带 loras：LoRA 齐了缺引擎时，设置页要说得清缺的是哪一头。"""
    root = _root(tmp_path, monkeypatch)
    _put(root, "QwenImage2.1/qwen-image-2.1-outpaint-v2.safetensors")
    built = caps.build(None, llm_ready=False)
    assert built["engine_ready"] is False
    assert built["loras"]["outpaint"]["available"] is True
    assert built["features"]["outpaint"] is True
    assert not [n for n in built["notes"] if "qwen-image-2.1-outpaint-v2.safetensors" in n]


def test_sam3_note_says_mask_leg(tmp_path, monkeypatch):
    """删除模式已走遮罩这条腿：notes 不能再写「删除不出控件」。"""
    _root(tmp_path, monkeypatch)
    notes = caps.build(MANIFEST, llm_ready=True)["notes"]
    sam3 = [n for n in notes if "SAM3" in n]
    assert sam3 and "删除模式不铺点选分割" in sam3[0]
    assert not any("删除模式依赖 SAM3" in n for n in notes)


def test_lora_row_names_the_engine_family(tmp_path, monkeypatch):
    """LoRA 行带引擎 header 签名认出来的那一族：编辑页的 LoRA 三发钉家族吃这一枚。

    旧写法只按能力位挑第一家 `lora && edit_multi_ref` 都真的族 —— 本机 krea2 两位都真
    （Krea2 的 LoRA 注入 M14-P3 已验收），扩图 / 换头 / 换身就被钉到 krea2，而那三发文件
    是 Qwen Image 2.1 的 LoRA，内核按签名显式拒（lora_family_*）。
    """
    root = _root(tmp_path, monkeypatch)
    _put(root, "QwenImage2.1/qwen-image-2.1-outpaint-v2.safetensors")
    seen = []

    def fake_engine_family(abs_path):
        seen.append(abs_path)
        return "qwen21" if abs_path else ""

    monkeypatch.setattr(caps, "engine_lora_family", fake_engine_family)
    probed = caps.probe_loras(paths.model_root())
    assert probed["outpaint"]["family"] == "qwen21"
    assert probed["head_swap"]["family"] == "", "文件不在盘上就没有可签名的对象"
    assert seen == [probed["outpaint"]["abs_path"], "", ""], "只有盘上那一发带路径去签名，缺的三发不喂空路径给引擎"
    assert caps.build(MANIFEST, llm_ready=True)["loras"]["outpaint"]["family"] == "qwen21"


def test_engine_lora_family_offline_is_empty(tmp_path):
    """引擎没装 / 文件读不动 / 签名零命中一律给空串：这一枚是「没有这条根据」，不是「某一族」。

    前端据此落回按能力位挑家族（`loraFamilyFor` 的 fallback），不在前端猜 family 名。
    """
    assert caps.engine_lora_family("") == ""
    assert caps.engine_lora_family(str(tmp_path / "nope.safetensors")) == ""
