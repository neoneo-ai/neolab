"""终端开机向导：「新机器 / 新模型库」的一次性交互设置脚本。

与 `neolab` CLI 分开 —— CLI 是 agent 口径（一命令 → 一份 JSON、退出码交给脚本），
这里是人口径（逐步确认、进度上屏、每步可跳）。两者共用同一套判据，不另立标准：

  · 模型缺口   = `catalog.gaps()`（与 `neolab models --gaps` 同源，只读文件名与目录）；
  · 批量取件   = `acquire.plan_family()` / `run_plan()`（与 `neolab download` 同源，
                 断点续传 + 校验 + 原子落位）；
  · 模型根     = `registry.MODEL_ROOT`（`--model-root` > `NEO_MODEL_ROOT` >
                 派生缺省 `<仓库根>/models`，自动建）；
  · 预装载探针 = `EngineAPI.run_preload()`（与 CLI 本地冷装载同一条解析链与执行体，
                 缺件报 `model_required`、显存不足报 `vram_oom`）。

教义：**向导是本地一次性工具，不要求引擎服务在跑** —— ①②③ 步不碰 GPU，④ 步预装载要卡、
无卡显式跳过；**只挡「取不到件 / 装不进去」，不挡「服务没起来」**。取件口径与 `download`
对齐：缺省只取必填（阻塞）条目，`--all` 连可选条目一起；已落位的发跳过（断点续传），
整仓条目（`repo_only`）不是错，给指引后跳过。

入口：`python -m neolab.core.wizard`（或 console script `neolab-wizard`）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from neolab.core import acquire, catalog as model_catalog, registry
from neolab.errors import EngineError

# 退出码与 `cli.py` 同词表（脚本消费侧不必记两套）。
EXIT_OK = 0
EXIT_INTERNAL = 1
EXIT_REJECTED = 2
EXIT_JOB_FAILED = 3
EXIT_TRANSPORT = 5
EXIT_INTERRUPTED = 130

# 网络类码 → EXIT_TRANSPORT（与 CLI download 的映射一致）。
TRANSPORT_CODES = acquire.TRANSPORT_CODES


# ---------------------------------------------------------------------------
# 纯判据函数：无 I/O、无网络、无 GPU —— 单测直打这一层。
# ---------------------------------------------------------------------------

def has_direct_source(item: dict) -> bool:
    """条目是否至少有一个带直链（path 非空）的来源。

    `path` 空 = 清单只认到仓库（整仓条目）：引擎不编造直链，这类条目向导不取件，
    给指引让用户去桌面端整仓浏览或手动落位（与 `plan_family` 的 `repo_only` 同口径）。
    """
    return any(str(s.get("path") or "") for s in (item.get("sources") or []))


def fetchable_items(gaps: dict, include_optional: bool = False) -> list:
    """批量取件候选 = 缺的 + 有直链源；缺省只取必填（阻塞）条目。

    引擎没有 hub 队列，故 unlike 网页版没有「在跑 / 排队 / 校验中」的排除项 ——
    取件逐发 fail-fast、已落位的由 `run_plan` 跳过，天然不与在途作业冲突。
    """
    out = []
    for entry in gaps.get("items") or []:
        if entry.get("present"):
            continue
        if not has_direct_source(entry):
            continue
        if not include_optional and not entry.get("required"):
            continue
        out.append(entry)
    return out


def group_by_family(items: list) -> dict:
    """取件候选按家族分组（取件迭代与上屏展示共用这一份分组）。"""
    grouped: dict = {}
    for item in items:
        grouped.setdefault(str(item.get("family") or ""), []).append(item)
    return grouped


def families_with_gaps(gaps: dict) -> list:
    """有缺口的家族：阻塞的排前面，其余按家族名。"""
    fams = [f for f in gaps.get("families") or [] if int(f.get("missing") or 0) > 0]
    return sorted(fams, key=lambda f: (not f.get("blocking"), str(f.get("family") or "")))


def ready_families(gaps: dict) -> list:
    """可预装载探针的家族：必填全在，且内核认得这一家。

    `engine_family_ready` 是清单事实（家族 id 在 `FAMILIES` 里）：内核不认的一家，
    文件齐也跑不起来，故不算可探针。`required_missing` 为 0 才算齐备（注意 0 是合法值，
    不能用 `or 1` 兜底——那会把 0 吞成 1）。
    """
    out = []
    for f in gaps.get("families") or []:
        rm = f.get("required_missing")
        rm = 1 if rm is None else int(rm)
        if rm == 0 and f.get("engine_family_ready"):
            out.append(f)
    return out


def verdict(gaps: dict, fetch: dict, probe: dict) -> dict:
    """放行判定：汇总当前缺口 / 取件结果 / 探针结果 → `{ready, blocking, warnings}`。

    口径（网页版「向导只挡取不到件」，引擎侧落在取不到件 / 装不进去）：
      · 取件后仍有必填缺（无直链 / 取件失败）→ blocked；
      · 任一家族取件显式失败 → blocked（带家族与错误码）；
      · 探针显式失败（model_required / vram_oom / ...）→ blocked；
      · 探针跳过（无卡 / 用户拒 / --no-probe）→ ready 但带「未验证」warning；
      · 无 blocking 项 → ready。
    """
    gaps = gaps or {}
    fetch = fetch or {}
    probe = probe or {}
    blocking: list = []
    warnings: list = []

    required_missing = int(gaps.get("required_missing") or 0)
    if required_missing > 0:
        blocking.append(f"仍缺 {required_missing} 项必填（无直链或取件失败）")

    for fam, info in (fetch.get("families") or {}).items():
        if isinstance(info, dict) and not info.get("ok", True):
            blocking.append((f"家族 {fam} 取件失败：[{info.get('code') or '?'}] "
                             f"{info.get('message') or ''}").rstrip())

    if probe.get("skipped"):
        warnings.append(f"预装载探针跳过（{probe.get('reason') or '用户/无'}），未验证权重能否进显存")
    elif not probe.get("ok", True):
        blocking.append((f"预装载探针失败：[{probe.get('code') or '?'}] "
                         f"{probe.get('message') or ''}").rstrip())

    return {"ready": not blocking, "blocking": blocking, "warnings": warnings}


# ---------------------------------------------------------------------------
# 配置与向导
# ---------------------------------------------------------------------------

@dataclass
class WizardConfig:
    """向导配置（全部来自命令行参数，见 `build_parser`）。"""
    family: str = ""        # 探针 / 取件预选家族（空 = 自动或询问）
    source: str = ""        # 取件源：modelscope | huggingface（空 = acquire 缺省 / env）
    all: bool = False       # 取件连可选条目一起（缺省只取必填 / 阻塞项）
    yes: bool = False       # 非交互：每步自动确认
    no_probe: bool = False  # 跳过步④ 预装载探针
    root: str = ""          # 模型根覆盖（缺省 registry.MODEL_ROOT / NEO_MODEL_ROOT）
    device: str = "cuda"    # 探针设备
    as_json: bool = False   # 结尾输出一份结构化汇总 JSON（缺省人读）


class WizardAbort(Exception):
    """向导提前退出（如清单不可用）：带退出码，由 `run` 收敛。"""

    def __init__(self, code: str, exit_code: int, message: str = ""):
        super().__init__(message or code)
        self.code = code
        self.exit_code = exit_code
        self.message = message


class TerminalWizard:
    """五步终端向导：① 健康 → ② 缺口 → ③ 取件 → ④ 预装载探针 → ⑤ 放行。

    测试接缝：`out/err/input_fn/probe_fn` 全可注入；步①②③走模块级 `catalog/registry/acquire`
    函数（测试 monkeypatch 它们），步④ 探针走 `probe_fn`（缺省 `_default_probe`，测试传替身）。
    纯判据函数（`verdict` 等）可独立单测，不经 I/O。
    """

    def __init__(self, cfg: WizardConfig, *, out=None, err=None, input_fn=None, probe_fn=None):
        self.cfg = cfg
        self.out = out if out is not None else sys.stdout
        self.err = err if err is not None else sys.stderr
        self.input = input_fn if input_fn is not None else input
        self.probe_fn = probe_fn if probe_fn is not None else self._default_probe
        self.root = Path(cfg.root) if cfg.root else registry.MODEL_ROOT
        self.catalog: dict = {}
        self.gaps: dict = {}
        self.steps: dict = {}

    # -- 上屏 / 交互辅助 ----------------------------------------------------------
    def _say(self, text: str = "") -> None:
        self.out.write(text + "\n")
        self.out.flush()

    def _warn(self, text: str) -> None:
        self.err.write(text + "\n")
        self.err.flush()

    def _header(self, text: str) -> None:
        self._say("")
        self._say(f"══ {text} ══")

    def _ask(self, prompt: str, default_yes: bool = True) -> bool:
        """确认。`--yes` 恒真并上屏；否则 prompt 走 `self.out`、读一行（EOF 按缺省值）。"""
        if self.cfg.yes:
            self._say(f"{prompt} [Y/n] y  (--yes 自动)")
            return True
        suffix = " [Y/n] " if default_yes else " [y/N] "
        while True:
            self.out.write(prompt + suffix)
            self.out.flush()
            try:
                answer = self.input().strip().lower()
            except EOFError:
                self.out.write("\n")
                return default_yes
            if not answer:
                return default_yes
            if answer in ("y", "yes"):
                return True
            if answer in ("n", "no"):
                return False
            self._say("  请输入 y 或 n")

    # -- ① 引擎健康 ---------------------------------------------------------------
    def step_health(self) -> dict:
        self._header("① 引擎健康")
        import torch
        from neolab.families.base import FAMILIES

        cat = model_catalog.load_catalog()
        self.catalog = cat
        root_ok = self.root.is_dir()
        cuda = bool(torch.cuda.is_available())
        vram_free = vram_total = 0
        if cuda:
            try:
                vram_free = torch.cuda.mem_get_info()[0] // 2**20
                vram_total = torch.cuda.get_device_properties(0).total_memory // 2**20
            except (RuntimeError, OSError):
                cuda = False
                self._warn("  CUDA 声称可用但读不到显存，按不可用处理")

        self._say(f"  模型根     : {self.root}" + ("" if root_ok else "  （目录不存在）"))
        cat_state = (f"OK  v{cat.get('version', '?')}" if cat.get("success")
                     else f"不可用（{cat.get('code') or '?'}）")
        self._say(f"  模型清单   : {cat_state}  {cat.get('path', '')}")
        for w in list(cat.get("warnings") or [])[:5]:
            self._warn(f"    · 清单警告：{w}")
        if cuda:
            self._say(f"  CUDA      : 可用  显存空闲 {vram_free} / 共 {vram_total} MiB")
        else:
            self._say("  CUDA      : 不可用  （步④ 预装载探针将跳过）")
        self._say(f"  注册家族   : {', '.join(sorted(FAMILIES)) or '(无)'}")

        result = {"cuda": cuda, "vram_free_mib": vram_free, "vram_total_mib": vram_total,
                  "families": sorted(FAMILIES), "model_root": str(self.root),
                  "model_root_exists": root_ok, "catalog_ok": bool(cat.get("success")),
                  "catalog_code": cat.get("code", ""), "catalog_version": cat.get("version", ""),
                  "catalog_warnings": list(cat.get("warnings") or [])}
        self.steps["health"] = result
        return result

    # -- ② 模型缺口 ---------------------------------------------------------------
    def step_gaps(self) -> dict:
        self._header("② 模型缺口")
        health = self.steps["health"]
        if not health["catalog_ok"]:
            code = health["catalog_code"] or "catalog_unavailable"
            self._warn(f"  模型清单不可用（{code}）：{health.get('catalog_warnings')}")
            raise WizardAbort(code, EXIT_REJECTED, "模型清单不可用")
        rows = registry.list_models(root=self.root)
        gaps = model_catalog.gaps(rows, catalog=self.catalog, model_root=self.root)
        if not gaps.get("success"):
            code = gaps.get("code") or "catalog_unavailable"
            self._warn(f"  模型清单不可用（{code}）：{gaps.get('path')} {gaps.get('warnings')}")
            raise WizardAbort(code, EXIT_REJECTED, "模型清单不可用")
        self.gaps = gaps
        fams = families_with_gaps(gaps)
        self._say(f"  扫到本机 {len(rows)} 个文件；缺 {gaps.get('missing_total', 0)} 项"
                  f"（必填缺 {gaps.get('required_missing', 0)}，约 {gaps.get('missing_gb', 0)} GB）")
        for f in fams:
            flag = "  [阻塞]" if f.get("blocking") else ""
            self._say(f"    · {f['family']}：缺 {f['missing']}/{f['total']}"
                      f"（必填 {f['required_missing']}，约 {f['missing_gb']} GB）{flag}")
        if not fams:
            self._say("  模型齐备，无缺口。")
        self.steps["gaps"] = {"ok": True, "missing_total": gaps.get("missing_total", 0),
                              "required_missing": gaps.get("required_missing", 0),
                              "missing_gb": gaps.get("missing_gb", 0),
                              "families_with_gaps": [f["family"] for f in fams]}
        return gaps


    # -- ③ 批量取件 ---------------------------------------------------------------
    def _make_progress(self, t0: float):
        """取件进度回调（字节口径，与 CLI `download` 同形；走 stderr，不脏 stdout 的 JSON）。"""
        def progress(done, total):
            pct = f"{done * 100 / total:.1f}%" if total else "?"
            rate = done / max(1e-9, time.time() - t0)
            self.err.write(f"    [取件] {done / 2**20:.1f}/{(total or 0) / 2**20:.1f} MiB"
                           f"（{pct}，{rate / 2**20:.1f} MiB/s）\n")
            self.err.flush()
        return progress

    def step_fetch(self) -> dict:
        self._header("③ 批量取件")
        candidates = fetchable_items(self.gaps, include_optional=self.cfg.all)
        if self.cfg.family:                       # --family 收窄到单家族
            candidates = [e for e in candidates if str(e.get("family") or "") == self.cfg.family]
        grouped = group_by_family(candidates)
        if self.cfg.family and self.cfg.family not in grouped:
            grouped = {self.cfg.family: []}      # 指了家但无缺口：照走 plan/run，如实报「已存在」
        summary = {"ok": True, "skipped": False, "families": {}, "downloaded": 0,
                   "exists": 0, "repo_only": 0, "bytes": 0, "transport_error": False}
        if not candidates and not grouped:
            self._say("  无可取件条目（无缺口，或缺口条目均无直链源）。")
            self.steps["fetch"] = summary
            return summary

        total_gb = round(sum(float(e.get("size_gb") or 0) for e in candidates), 2)
        self._say(f"  待取 {len(candidates)} 项、约 {total_gb} GB，源 "
                  f"{self.cfg.source or '缺省'}" + ("（含可选）" if self.cfg.all else ""))
        for fam, items in grouped.items():
            self._say(f"    · {fam}：{len(items)} 项")
        if not self._ask("  开始取件？"):
            self._say("  已跳过取件（模型仍缺，放行判定会如实报阻塞）。")
            summary.update({"skipped": True})
            self.steps["fetch"] = summary
            return summary

        settings = acquire.resolve_settings(source=self.cfg.source or None)
        t0 = time.time()
        for fam in grouped:
            info = {"ok": True, "code": "", "message": "", "downloaded": 0,
                    "exists": 0, "repo_only": 0, "bytes": 0}
            try:
                plan = acquire.plan_family(fam, all_roles=self.cfg.all, settings=settings,
                                           root=self.root, catalog=self.catalog)
                results = acquire.run_plan(plan, settings=settings,
                                           progress=self._make_progress(t0))
            except EngineError as exc:
                info.update({"ok": False, "code": exc.code, "message": exc.message})
                self._warn(f"    ✗ {fam} 取件失败：[{exc.code}] {exc.message}")
                summary["ok"] = False
                summary["transport_error"] = summary["transport_error"] or exc.code in TRANSPORT_CODES
                summary["families"][fam] = info
                continue
            for r in results:
                status = r.get("status")
                if status in ("downloaded", "resumed"):
                    nbytes = int(r.get("bytes") or 0)
                    info["downloaded"] += 1
                    info["bytes"] += nbytes
                    summary["downloaded"] += 1
                    summary["bytes"] += nbytes
                elif status == "exists":
                    info["exists"] += 1
                    summary["exists"] += 1
                elif status == "repo_only":
                    info["repo_only"] += 1
                    summary["repo_only"] += 1
                    self._say(f"    ! {r.get('name') or r.get('id')}：{r.get('guidance', '整仓条目，需手动落位')}")
            self._say(f"    ✓ {fam}：下载 {info['downloaded']}、已存在 {info['exists']}"
                      f"（约 {round(info['bytes'] / 2**30, 2)} GB）")
            summary["families"][fam] = info

        # 取件后重扫缺口：探针选家与放行判定以盘上事实为准（没下载则不必重扫）
        if summary["downloaded"] > 0:
            try:
                self.gaps = model_catalog.gaps(registry.list_models(root=self.root),
                                               catalog=self.catalog, model_root=self.root)
            except EngineError:
                pass
        self.steps["fetch"] = summary
        return summary


    # -- ④ 预装载探针 -------------------------------------------------------------
    def step_probe(self) -> dict:
        self._header("④ 预装载探针")
        if self.cfg.no_probe:
            self._say("  跳过（--no-probe）。")
            r = {"skipped": True, "reason": "--no-probe", "ok": True}
            self.steps["probe"] = r
            return r
        import torch
        if not torch.cuda.is_available():
            self._say("  无 CUDA：预装载探针需要 GPU，跳过（权重未经装载验证）。")
            r = {"skipped": True, "reason": "no_cuda", "ok": True}
            self.steps["probe"] = r
            return r
        family = self._pick_probe_family()
        if not family:
            self._say("  没有可探针的齐备家族（必填模型仍缺），跳过。")
            r = {"skipped": True, "reason": "no_ready_family", "ok": True}
            self.steps["probe"] = r
            return r
        if not self._ask(f"  对家族 {family!r} 做预装载探针？"):
            self._say("  跳过。")
            r = {"skipped": True, "reason": "user_declined", "ok": True}
            self.steps["probe"] = r
            return r
        self._say(f"  正在预装载 {family} …（把家族权重装进显存，可能需要一会儿）")
        r = self.probe_fn(family)
        r.setdefault("family", family)
        if r.get("ok"):
            self._say(f"  ✓ 探针成功：{family} 权重已进显存"
                      f"（装载墙钟 {float(r.get('loaded_seconds') or 0):.1f}s）")
        else:
            self._warn(f"  ✗ 探针失败：[{r.get('code', '?')}] {r.get('message', '')}")
        self.steps["probe"] = r
        return r

    def _pick_probe_family(self) -> str:
        """探针家族选择：`--family` 优先；唯一齐备家自动；多家列出请用户选；无齐备家返空。"""
        if self.cfg.family:
            return self.cfg.family
        ready = ready_families(self.gaps)
        if len(ready) == 1:
            return str(ready[0].get("family") or "")
        if not ready:
            return ""
        self._say("  齐备家族（必填全在）：")
        names = []
        for i, f in enumerate(ready, 1):
            fam = str(f.get("family") or "")
            names.append(fam)
            self._say(f"    {i}. {fam}")
        while True:
            self.out.write("  选择要探针的家族（编号或名字，空 = 跳过）: ")
            self.out.flush()
            try:
                ans = self.input().strip()
            except EOFError:
                self.out.write("\n")
                return ""
            if not ans:
                return ""
            if ans.isdigit() and 1 <= int(ans) <= len(ready):
                return names[int(ans) - 1]
            if ans in names:
                return ans
            self._say("  无效选择，请重输")

    def _default_probe(self, family: str) -> dict:
        """本地冷装载探针：`EngineAPI.run_preload`（与 CLI 本地模式同一条解析链与执行体）。

        缺件 = `model_required` / `model_not_found`，显存不足 = `vram_oom`，
        家族认不出 = `family_unsupported` —— 一律原样冒出来，不吞码、不兜底。
        """
        from neolab.core.api import EngineAPI
        try:
            api = EngineAPI(device=self.cfg.device)
            out = api.run_preload({"family": family})
            metrics = dict(out.get("metrics") or {})
            return {"ok": True, "family": family,
                    "loaded_seconds": float(metrics.get("loaded_seconds") or 0),
                    "roles": list(metrics.get("roles") or []), "quant": metrics.get("quant", "")}
        except EngineError as exc:
            return {"ok": False, "family": family, "code": exc.code,
                    "message": exc.message, "details": dict(exc.details or {})}


    # -- ⑤ 放行 ---------------------------------------------------------------
    def step_release(self) -> dict:
        self._header("⑤ 放行小结")
        fetch = self.steps.get("fetch") or {}
        probe = self.steps.get("probe") or {}
        v = verdict(self.gaps, fetch, probe)
        self._say(f"  取件      : 下载 {fetch.get('downloaded', 0)} 项"
                  f"（约 {round(fetch.get('bytes', 0) / 2**30, 2)} GB）、已存在 {fetch.get('exists', 0)} 项"
                  + (f"、整仓指引 {fetch.get('repo_only', 0)} 项" if fetch.get("repo_only") else ""))
        self._say(f"  剩余必填缺 : {self.gaps.get('required_missing', 0)} 项")
        if probe.get("skipped"):
            self._say("  预装载    : 跳过")
        elif probe.get("ok"):
            self._say(f"  预装载    : ✓ {probe.get('family')} 探针通过")
        else:
            self._say(f"  预装载    : ✗ 探针失败 [{probe.get('code')}]")
        self._say("")
        if v["ready"]:
            tail = "、权重探针通过" if not probe.get("skipped") else "（未做装载验证）"
            self._say(f"  ★ 就绪：模型已就位{tail}，可以开始出图。")
        else:
            self._say("  ✗ 未就绪，仍被阻塞：")
            for b in v["blocking"]:
                self._say(f"    · {b}")
        for w in v["warnings"]:
            self._warn(f"  · {w}")
        self.steps["verdict"] = v
        return v

    def _summary_payload(self) -> dict:
        """结构化汇总（`--json` 输出；也是步⑤人读展示的数据源）。"""
        return {"ok": (self.steps.get("verdict") or {}).get("ready", False),
                "model_root": str(self.root),
                "health": dict(self.steps.get("health") or {}),
                "gaps": {"missing_total": (self.gaps or {}).get("missing_total", 0),
                         "required_missing": (self.gaps or {}).get("required_missing", 0),
                         "missing_gb": (self.gaps or {}).get("missing_gb", 0)},
                "fetch": self.steps.get("fetch") or {},
                "probe": self.steps.get("probe") or {},
                "verdict": self.steps.get("verdict") or {}}

    def run(self) -> int:
        """跑完五步，返回进程退出码。每步可跳；任何 EngineError / Ctrl-C 都收敛成退出码。"""
        self._say("Neo 引擎 · 终端开机向导")
        self._say(f"模型根：{self.root}")
        try:
            self.step_health()
            if not self.steps["health"]["catalog_ok"]:
                self._say("")
                self._warn("  模型清单不可用：向导无法评估缺口 / 取件，退出（检查 catalog/models.json）。")
                return EXIT_REJECTED
            self.step_gaps()
            self.step_fetch()
            self.step_probe()
            v = self.step_release()
            if v["ready"]:
                return EXIT_OK
            return EXIT_TRANSPORT if (self.steps.get("fetch") or {}).get("transport_error") \
                else EXIT_REJECTED
        except WizardAbort as exc:
            self._say("")
            self._warn(f"  提前退出 [{exc.code}]：{exc.message}")
            return exc.exit_code
        except KeyboardInterrupt:
            self._say("")
            self._warn("  已中断（Ctrl-C）。已下载的发是原子落位的，重跑断点续传。")
            return EXIT_INTERRUPTED
        except EngineError as exc:      # 兜底：未预期的引擎错误也显式报码，不裸 traceback
            self._say("")
            self._warn(f"  引擎错误 [{exc.code}]：{exc.message}")
            return EXIT_TRANSPORT if exc.code in TRANSPORT_CODES else EXIT_REJECTED
        finally:
            if self.cfg.as_json:
                self.out.write(json.dumps(self._summary_payload(), ensure_ascii=False,
                                          default=str) + "\n")
                self.out.flush()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="neolab-wizard",
        description="终端开机向导：引擎健康 → 模型缺口 → 批量取件 → 预装载探针 → 放行"
                    "（独立交互脚本，与 neolab CLI 分开；判据同源）。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--yes", "-y", action="store_true", help="非交互：每步自动确认")
    p.add_argument("--family", default="", help="探针 / 取件预选家族（空 = 自动或询问）")
    p.add_argument("--source", default="", choices=("", "modelscope", "huggingface"),
                   help="取件源（空 = acquire 缺省 / env）")
    p.add_argument("--all", action="store_true", help="取件连可选条目一起（缺省只取必填 / 阻塞项）")
    p.add_argument("--no-probe", action="store_true", help="跳过步④ 预装载探针")
    p.add_argument("--root", default="", help="模型根覆盖（缺省 NEO_MODEL_ROOT / F:\\models）")
    p.add_argument("--device", default="cuda", help="探针设备")
    p.add_argument("--json", dest="as_json", action="store_true",
                   help="结尾输出一份结构化汇总 JSON（缺省人读）")
    return p


def main(argv=None, *, stdin=None, stdout=None, stderr=None) -> int:
    """向导入口：返回进程退出码（`python -m neolab.core.wizard` 与 console script 共用）。

    测试接缝与 CLI 同款：`stdin/stdout/stderr` 换掉流；`catalog/registry/acquire` 由测试
    monkeypatch；步④ 探针可经 `TerminalWizard(probe_fn=...)` 注入（`main` 不直接暴露，
    测试构造 `TerminalWizard` 时传）。
    """
    args = build_parser().parse_args(argv)
    cfg = WizardConfig(family=args.family, source=args.source, all=bool(args.all),
                       yes=bool(args.yes), no_probe=bool(args.no_probe), root=args.root,
                       device=args.device, as_json=bool(args.as_json))
    input_fn = None
    if stdin is not None:
        def input_fn():
            line = stdin.readline()
            if not line:
                raise EOFError
            return line.rstrip("\n")
    wizard = TerminalWizard(cfg, out=stdout, err=stderr, input_fn=input_fn)
    return wizard.run()


if __name__ == "__main__":
    raise SystemExit(main())