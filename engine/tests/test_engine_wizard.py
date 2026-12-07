"""终端开机向导测试：零网络、零 GPU、零真模型库。

纯判据函数（`has_direct_source` / `fetchable_items` / `verdict` 等）直打；运行器（`TerminalWizard`）
用假 input / 假 probe 驱动，`catalog/registry/acquire` 经 monkeypatch 换掉 —— 判据与
`neolab models --gaps` / `download` 逐位同源（测试只验证向导的编排与放行，不重测取件链）。
"""
import io
import json

import pytest

from neolab.engine import acquire, catalog as model_catalog, registry, wizard
from neolab.errors import EngineError


# ---------------- 夹具与替身 ----------------

def mk_item(id, family, role="vae", required=True, present=False, has_path=True, size_gb=1.0):
    """清洗形清单条目（`gaps` / `fetchable_items` 吃这一形）。"""
    path = f"vae/{id}.safetensors" if has_path else ""
    sources = [{"source": "modelscope", "repo": "org/repo", "path": path,
                "sha256": "", "size_bytes": int(size_gb * 2**30) if has_path else 0}]
    return {"id": id, "family": family, "role": role, "kind": role, "category": "vae",
            "files": [f"{id}.safetensors"], "required": required, "sources": sources,
            "present": present, "local": None, "size_gb": size_gb}


def build_gaps(items, family_ready=None):
    """模拟 `catalog.gaps` 输出形状（聚合口径与真函数一致），供 monkeypatch 注入。"""
    family_ready = family_ready or {}
    by_fam = {}
    for it in items:
        by_fam.setdefault(it["family"], []).append(it)
    families = []
    for fam, entries in by_fam.items():
        missing = [e for e in entries if not e.get("present")]
        req_missing = [e for e in missing if e.get("required")]
        families.append({"family": fam, "total": len(entries), "missing": len(missing),
                         "required_missing": len(req_missing), "blocking": bool(req_missing),
                         "missing_gb": round(sum(float(e.get("size_gb") or 0) for e in missing), 2),
                         "engine_family_ready": family_ready.get(fam, True)})
    return {"success": True, "code": "", "path": "<fake>", "warnings": [], "items": items,
            "families": sorted(families, key=lambda f: f["family"]),
            "missing_total": sum(f["missing"] for f in families),
            "required_missing": sum(f["required_missing"] for f in families),
            "missing_gb": round(sum(f["missing_gb"] for f in families), 2)}


CAT_OK = {"success": True, "code": "", "path": "<fake>", "version": "v-test",
          "warnings": [], "items": [], "families": []}


def fake_settings(source=None, **kw):
    return acquire.AcquireSettings(source=source or "modelscope")


# ---------------- 纯判据 ----------------

def test_has_direct_source():
    assert wizard.has_direct_source(mk_item("a", "f", has_path=True)) is True
    assert wizard.has_direct_source(mk_item("a", "f", has_path=False)) is False
    assert wizard.has_direct_source({"sources": []}) is False


def test_fetchable_items_filters():
    gaps = build_gaps([
        mk_item("miss_req", "f1", required=True, present=False),          # 取
        mk_item("miss_opt", "f1", required=False, present=False),         # 缺省不取
        mk_item("present", "f1", required=True, present=True),            # 已在，不取
        mk_item("nopath", "f2", required=True, present=False, has_path=False),  # 无直链，不取
    ])
    default = wizard.fetchable_items(gaps)
    assert [e["id"] for e in default] == ["miss_req"]
    allv = wizard.fetchable_items(gaps, include_optional=True)
    assert [e["id"] for e in allv] == ["miss_req", "miss_opt"]


def test_group_by_family():
    grouped = wizard.group_by_family([mk_item("a", "f1"), mk_item("b", "f2"), mk_item("c", "f1")])
    assert sorted(grouped) == ["f1", "f2"]
    assert len(grouped["f1"]) == 2


def test_families_with_gaps_blocking_first():
    gaps = build_gaps([
        mk_item("a", "blocked_fam", required=True, present=False),
        mk_item("b", "opt_fam", required=False, present=False),
        mk_item("c", "full_fam", required=True, present=True),
    ])
    fams = wizard.families_with_gaps(gaps)
    assert [f["family"] for f in fams] == ["blocked_fam", "opt_fam"]   # full_fam 无缺口，不列
    assert fams[0]["blocking"] is True


def test_ready_families():
    gaps = build_gaps([
        mk_item("a", "ready", required=True, present=True),
        mk_item("b", "missing", required=True, present=False),
        mk_item("c", "unrecog", required=True, present=True),
    ], family_ready={"ready": True, "missing": True, "unrecog": False})
    assert [f["family"] for f in wizard.ready_families(gaps)] == ["ready"]


def test_verdict_ready_when_all_green():
    v = wizard.verdict(build_gaps([mk_item("a", "f", present=True)]),
                       {"ok": True, "families": {}}, {"skipped": True, "reason": "no_cuda"})
    assert v["ready"] is True and v["blocking"] == [] and v["warnings"]


def test_verdict_blocked_by_required_missing():
    v = wizard.verdict(build_gaps([mk_item("a", "f", required=True, present=False)]),
                       {"ok": True, "families": {}}, {"skipped": True})
    assert v["ready"] is False and any("必填" in b for b in v["blocking"])


def test_verdict_blocked_by_probe_failure():
    gaps = build_gaps([mk_item("a", "f", present=True)])
    v = wizard.verdict(gaps, {"ok": True, "families": {}},
                       {"ok": False, "code": "vram_oom", "message": "显存不足"})
    assert v["ready"] is False and any("vram_oom" in b for b in v["blocking"])


def test_verdict_blocked_by_fetch_failure():
    gaps = build_gaps([mk_item("a", "f", required=True, present=False)])
    v = wizard.verdict(gaps, {"ok": False, "families": {"f": {"ok": False, "code": "http_error"}}},
                       {"skipped": True})
    assert v["ready"] is False and any("http_error" in b for b in v["blocking"])


# ---------------- 运行器（替身驱动，零网络/GPU/盘） ----------------

def _wire(monkeypatch, *, catalog=CAT_OK, rows=None, gaps_fn=None, plan_fn=None, run_plan_fn=None):
    """把 catalog/registry/acquire 换成替身，驱动向导步①②③。"""
    monkeypatch.setattr(wizard.model_catalog, "load_catalog", lambda *a, **k: dict(catalog))
    monkeypatch.setattr(wizard.registry, "list_models", lambda root=None, detect=True: list(rows or []))
    if gaps_fn is not None:
        monkeypatch.setattr(wizard.model_catalog, "gaps", gaps_fn)
    monkeypatch.setattr(wizard.acquire, "resolve_settings", fake_settings)
    if plan_fn is not None:
        monkeypatch.setattr(wizard.acquire, "plan_family", plan_fn)
    if run_plan_fn is not None:
        monkeypatch.setattr(wizard.acquire, "run_plan", run_plan_fn)


def _mk(cfg, *, lines=None, probe_fn=None, out=None, err=None):
    out = out if out is not None else io.StringIO()
    err = err if err is not None else io.StringIO()
    input_fn = None
    if lines is not None:
        it = iter(lines)
        def input_fn():
            try:
                return next(it)
            except StopIteration:
                raise EOFError
    return wizard.TerminalWizard(cfg, out=out, err=err, input_fn=input_fn, probe_fn=probe_fn), out, err


def test_runner_happy_no_probe(monkeypatch):
    state = {"fetched": False}
    def gaps_fn(listing, catalog=None, model_root=None):
        items = [mk_item("a", "fam1", required=True, present=True)] if state["fetched"] \
            else [mk_item("a", "fam1", required=True, present=False)]
        return build_gaps(items)
    def plan_fn(family, **kw):
        return [{"id": "a", "family": "fam1", "role": "vae", "status": "planned",
                 "name": "a.safetensors", "dest": "<t>/a.safetensors", "size_bytes": 100}]
    def run_fn(plan, **kw):
        state["fetched"] = True
        return [{**p, "status": "downloaded", "bytes": 100} for p in plan]
    _wire(monkeypatch, gaps_fn=gaps_fn, plan_fn=plan_fn, run_plan_fn=run_fn)
    w, out, err = _mk(wizard.WizardConfig(yes=True, no_probe=True))
    assert w.run() == wizard.EXIT_OK
    assert w.steps["fetch"]["downloaded"] == 1
    assert w.steps["verdict"]["ready"] is True


def test_runner_catalog_unavailable(monkeypatch):
    _wire(monkeypatch, catalog={"success": False, "code": "catalog_missing", "path": "<fake>",
                                "version": "", "warnings": ["坏条目"], "items": [], "families": []})
    w, out, err = _mk(wizard.WizardConfig(yes=True, no_probe=True))
    assert w.run() == wizard.EXIT_REJECTED
    assert "模型清单不可用" in err.getvalue()


def test_runner_fetch_transport_error(monkeypatch):
    def gaps_fn(listing, catalog=None, model_root=None):
        return build_gaps([mk_item("a", "fam1", required=True, present=False)])
    def plan_fn(family, **kw):
        return [{"id": "a", "family": "fam1", "status": "planned", "name": "a", "dest": "<t>/a"}]
    def run_fn(plan, **kw):
        raise EngineError("download_source_unreachable", "网络不可达")
    _wire(monkeypatch, gaps_fn=gaps_fn, plan_fn=plan_fn, run_plan_fn=run_fn)
    w, out, err = _mk(wizard.WizardConfig(yes=True, no_probe=True))
    assert w.run() == wizard.EXIT_TRANSPORT
    assert w.steps["fetch"]["transport_error"] is True
    assert w.steps["verdict"]["ready"] is False


def test_runner_fetch_repo_only_not_error(monkeypatch):
    def gaps_fn(listing, catalog=None, model_root=None):
        return build_gaps([mk_item("a", "fam1", required=True, present=False)])
    def plan_fn(family, **kw):
        return [{"id": "a", "family": "fam1", "status": "repo_only", "name": "",
                 "guidance": "整仓浏览", "dest": ""}]
    def run_fn(plan, **kw):
        return [dict(p) for p in plan]
    _wire(monkeypatch, gaps_fn=gaps_fn, plan_fn=plan_fn, run_plan_fn=run_fn)
    w, out, err = _mk(wizard.WizardConfig(yes=True, no_probe=True))
    code = w.run()
    # repo_only 不是错（取件 ok），但必填仍缺 → 放行 blocked（无直链取不到）
    assert w.steps["fetch"]["ok"] is True
    assert w.steps["fetch"]["repo_only"] == 1
    assert w.steps["verdict"]["ready"] is False
    assert code == wizard.EXIT_REJECTED


def test_runner_probe_failure(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    _wire(monkeypatch, gaps_fn=lambda l, catalog=None, model_root=None:
          build_gaps([mk_item("a", "fam1", present=True)]))
    probe = lambda fam: {"ok": False, "code": "vram_oom", "message": "显存不足"}
    w, out, err = _mk(wizard.WizardConfig(yes=True), probe_fn=probe)
    assert w.run() == wizard.EXIT_REJECTED
    assert w.steps["probe"]["ok"] is False
    assert any("vram_oom" in b for b in w.steps["verdict"]["blocking"])


def test_runner_probe_skipped_no_cuda(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    _wire(monkeypatch, gaps_fn=lambda l, catalog=None, model_root=None:
          build_gaps([mk_item("a", "fam1", present=True)]))
    w, out, err = _mk(wizard.WizardConfig(yes=True))
    assert w.run() == wizard.EXIT_OK
    assert w.steps["probe"] == {"skipped": True, "reason": "no_cuda", "ok": True}
    assert w.steps["verdict"]["ready"] is True


def test_runner_probe_success(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    _wire(monkeypatch, gaps_fn=lambda l, catalog=None, model_root=None:
          build_gaps([mk_item("a", "fam1", present=True)]))
    probe = lambda fam: {"ok": True, "loaded_seconds": 3.2, "roles": ["vae"]}
    w, out, err = _mk(wizard.WizardConfig(yes=True), probe_fn=probe)
    assert w.run() == wizard.EXIT_OK
    assert w.steps["probe"]["ok"] is True
    assert w.steps["verdict"]["ready"] is True
    assert "探针成功" in out.getvalue()


def test_runner_yes_needs_no_input(monkeypatch):
    def input_fn():
        raise AssertionError("--yes 不应读取输入")
    state = {"fetched": False}
    def gaps_fn(listing, catalog=None, model_root=None):
        return build_gaps([mk_item("a", "fam1", present=True)] if state["fetched"]
                          else [mk_item("a", "fam1", required=True, present=False)])
    def plan_fn(family, **kw):
        return [{"id": "a", "family": "fam1", "status": "planned", "name": "a", "dest": "<t>/a"}]
    def run_fn(plan, **kw):
        state["fetched"] = True
        return [{**p, "status": "downloaded", "bytes": 10} for p in plan]
    _wire(monkeypatch, gaps_fn=gaps_fn, plan_fn=plan_fn, run_plan_fn=run_fn)
    w = wizard.TerminalWizard(wizard.WizardConfig(yes=True, no_probe=True),
                              out=io.StringIO(), err=io.StringIO(), input_fn=input_fn)
    assert w.run() == wizard.EXIT_OK


def test_runner_interactive_decline_fetch(monkeypatch):
    # 用户在取件确认处拒绝 → 取件跳过、模型仍缺 → 放行 blocked
    _wire(monkeypatch, gaps_fn=lambda l, catalog=None, model_root=None:
          build_gaps([mk_item("a", "fam1", required=True, present=False)]))
    w, out, err = _mk(wizard.WizardConfig(no_probe=True), lines=["n"])
    code = w.run()
    assert code == wizard.EXIT_REJECTED
    assert w.steps["fetch"]["skipped"] is True
    assert w.steps["verdict"]["ready"] is False


def test_json_summary(monkeypatch):
    _wire(monkeypatch, gaps_fn=lambda l, catalog=None, model_root=None:
          build_gaps([mk_item("a", "fam1", present=True)]))
    out = io.StringIO()
    w = wizard.TerminalWizard(wizard.WizardConfig(yes=True, no_probe=True, as_json=True),
                              out=out, err=io.StringIO())
    assert w.run() == wizard.EXIT_OK
    payload = json.loads(out.getvalue().strip().splitlines()[-1])
    assert payload["ok"] is True
    assert payload["verdict"]["ready"] is True


def test_main_entry(monkeypatch):
    _wire(monkeypatch, gaps_fn=lambda l, catalog=None, model_root=None:
          build_gaps([mk_item("a", "fam1", present=True)]))
    out, err = io.StringIO(), io.StringIO()
    code = wizard.main(["--yes", "--no-probe"], stdin=io.StringIO(""), stdout=out, stderr=err)
    assert code == wizard.EXIT_OK
    assert "就绪" in out.getvalue()


def test_live_catalog_wiring(monkeypatch, tmp_path):
    """活体接线冒烟：真清单 + 真 `gaps` + 真 `plan_family`（只 stub `run_plan` 防 GB 级下载）。

    临时空根 → 缺口全缺；`run_plan` 替身不落位 → 必填仍缺 → 放行 blocked（退出码 2 属预期）。
    验的是向导与真实 `catalog/registry/acquire` 的**签名与组合**不炸，不是取件结果。
    """
    cat = model_catalog.load_catalog()
    if not cat.get("success"):
        pytest.skip(f"真清单不可用：{cat.get('code')}")
    families = cat.get("families") or []
    if not families:
        pytest.skip("真清单为空")
    fam = families[0]
    seen = {}

    def fake_run_plan(plan, *, settings=None, force=False, transport=None, progress=None):
        seen["plan"] = plan
        return [{**p, "status": "exists", "bytes": 0} for p in plan if p.get("status") != "repo_only"]

    monkeypatch.setattr(wizard.acquire, "run_plan", fake_run_plan)
    w, out, err = _mk(wizard.WizardConfig(yes=True, no_probe=True, family=fam,
                                          source="modelscope", root=str(tmp_path)))
    code = w.run()
    assert code in (wizard.EXIT_OK, wizard.EXIT_REJECTED)
    assert "plan" in seen                       # 真 plan_family 被走到并产出计划
    assert w.steps["health"]["catalog_ok"] is True
    # 真清单的家族都在 FAMILIES 里（health 步报的注册家族非空）
    assert w.steps["health"]["families"]