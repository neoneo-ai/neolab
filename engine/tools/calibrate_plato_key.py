"""Plato Key 标定：把小号 Qwen3-VL donor 条件器的 hidden ridge-投影进 H3 的 5120-d 条件空间。

借 tela / ComfyUI-PlatoKeys 的**思路**（closed-form float64 ridge + 仿射 key），实现自研。
产物是一个 41-84MB 的 key safetensors，推理时 `parts/h3/te.py:encode_prompt(..., plato_key=...)`
用它把 donor hidden 投成 32B target 的条件产出 —— 磁盘 -80%+、冷 prompt 编码快数倍。
语料里带参考图（`reference_images:` 字段）的条目额外产**视觉支**：第二套仿射
（`weight_vision / mu_x_vision / mu_y_vision` 标准名），apply 时 tag==0 行（fl2va 锚点 /
ref2va 参考的视觉块）走视觉支、其余走文本支；视觉行存在但 N_vis_train < d_source = 欠定显式拒。

两条路：
  A. GPU 真标定（**必须在 GPU 窗内跑**，见 engine/AGENTS.md 硬口径）：target 走生产口径
     int8 码直挂（`load_te_full(quant=int8)`，常驻 ~24 GiB，不是 bf16 的 48 GiB）+ 逐层流式上卡，
     donor 走 `load_donor_full` 整模（visual + language_model，bf16 反量化）+ 逐层流式；
     sequential（target 全编完->释放->donor），峰值 RAM = target 一档。
     窗口封装（unload Strata -> 跑标定 -> 恢复；运行中不与 Strata 会话交互）：
       python scripts/harness/gpu_window.py --hold-down --min-free-ram-gb=35 -- ^
         <venv python> tools/calibrate_plato_key.py ^
           --donor  <model_root>/text_encoders/qwen3vl_8b_int8_convrot.safetensors ^
           --prompts <held-out prompts>.txt --out <model_root>/plato_keys/h3_8b.safetensors
     语料：分隔档模式（`===`/`---` 分条）支持多行块，块内可选 `reference_images:` 行
     （`;`/`,` 分隔路径，相对路径按语料文件目录解析）—— 带参考图的条目走视觉支；
     行模式（无分隔行）= 一行一条纯文本（兼容旧起步集）。严格 held-out，别用将来推理的
     prompt；donor/target 同一 tokenizer（都是 Qwen 系，vocab 151936）=> 同 prompt 同 token
     数 => hidden 逐行对齐。target 缺省 = te.TE_PATH（H3 32B TE），--target 可覆盖。
  B. 数学路（CPU 可跑，标定/保存/保真度全链验证，不装编码器）：
       python tools/calibrate_plato_key.py --from-hiddens X.pt Y.pt --out key.safetensors
       python tools/calibrate_plato_key.py --from-hiddens X.pt Y.pt ^
            --vision-x VX.pt --vision-y VY.pt --out dual.safetensors
       python tools/calibrate_plato_key.py --from-snapshot <out>.hiddens.pt --out key.safetensors
     X.pt = donor hidden [N, d_source]、Y.pt = target hidden [N, 5120]（预抽取，逐行对齐）；
     --from-snapshot 读 GPU 路 --save-hiddens 的产物（含 counts，holdout 切分可重跑，扫 λ 用）。

conditioning 口径 = 末层未归一化 hidden（与 te.py:encode_prompt 钩子同源：32B 是第 50 层、
donor 是末层）。保真度 = 投影 vs target 的逐 token 余弦均值（落进 key metadata 供追溯）；
dual key 报文本/视觉两套 train/holdout 读数。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch

# tools/ 是驱动脚本（不被 import），可越零件/核心 import（R3/R7/R8 豁免）
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neolab.core import registry  # noqa: E402
from neolab.parts.h3 import plato  # noqa: E402
from neolab.parts.h3.plato import (  # noqa: E402
    apply_plato_key, cosine_fidelity, record_meta_path, ridge_solve, save_plato_key,
)


def _abs(p):
    """相对参按 CWD 转绝对（与装载侧裸 Path 语义同一口径），再交给 record_meta_path。"""
    p = Path(p)
    return p if p.is_absolute() else Path.cwd() / p

DEFAULT_TARGET = None  # 缺省落 te.TE_PATH（H3 32B TE 的唯一真源，含 NEO_TE 环境变量覆盖）


def _resolve_target(explicit):
    if explicit:
        return explicit
    from neolab.parts.h3.te import TE_PATH
    if not TE_PATH:
        raise SystemExit("[cli_flag_invalid] --target not given and env NEO_TE unset: "
                         "pass the H3 32B TE safetensors explicitly or set NEO_TE")
    return TE_PATH


def calibrate_and_save(x, y, out, lam=1e-3, save_dtype=torch.float32, extra_metadata=None,
                       xv=None, yv=None):
    """ ridge 标定 -> 保真度 -> 落 key。x [N, d_source]、y [N, d_target]（逐行对齐）。

    xv/yv = 视觉支（逐行对齐的 donor/target 视觉行 [Nv, d]）；None = 纯文本 key。
    数学路不做 holdout（in-sample 读数）；holdout 切分走 --from-snapshot / GPU 路。
    返回报告 dict（donor/target 维数、λ、token 数、contrast、落点；视觉支另报一套）。
    CPU 可跑（数学路核心）。
    """
    x = x.detach().cpu()
    y = y.detach().cpu()
    weight, mu_x, mu_y = ridge_solve(x, y, lam=lam)
    key = {"schema": plato.SCHEMA_RIDGE, "weight": weight, "mu_x": mu_x, "mu_y": mu_y}
    projected = apply_plato_key(x, key)
    contrast = cosine_fidelity(projected, y)
    vision, meta_v, report_v = None, {}, {}
    if xv is not None:
        xv, yv = xv.detach().cpu(), yv.detach().cpu()
        if xv.shape[1] != x.shape[1]:
            raise ValueError(f"视觉支 d_source {xv.shape[1]} != 文本支 {x.shape[1]}（同一发 donor）")
        wv, mvx, mvy = ridge_solve(xv, yv, lam=lam)
        key_v = {"schema": plato.SCHEMA_RIDGE, "weight": wv, "mu_x": mvx, "mu_y": mvy}
        contrast_v = cosine_fidelity(apply_plato_key(xv, key_v), yv)
        vision = (wv, mvx, mvy)
        meta_v = {"vision_contrast": round(contrast_v, 6), "n_vision_tokens": int(xv.shape[0])}
        report_v = {"n_vision_tokens": int(xv.shape[0]),
                    "contrast_vision": round(contrast_v, 6)}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_plato_key(out, weight, mu_x, mu_y, contrast=contrast,
                   dtype=save_dtype, extra_metadata=dict(extra_metadata or {}, **meta_v),
                   vision=vision)
    report = {"out": str(out), "n_tokens": int(x.shape[0]),
              "d_source": int(x.shape[1]), "d_target": int(y.shape[1]), "lambda": lam,
              "contrast": round(contrast, 6), "save_dtype": str(save_dtype).replace("torch.", "")}
    report.update(report_v)
    return report


def calibrate_holdout(x, y, counts, out, lam=1e-3, holdout_every=5,
                      save_dtype=torch.float32, extra_metadata=None,
                      xv=None, yv=None, counts_v=None):
    """按 prompt holdout 切分标定：ridge 只在 train 行上解，保真度分 in-sample（train）与
    out-of-sample（holdout）两档报 —— holdout 才是 honest 的泛化读数（in-sample 在欠定时会
    虚高到 ~1.0，不能当质量看）。

    counts[i] = 第 i 条 prompt 的 token 行数。交错 holdout（`i % holdout_every == 0` 入 holdout，
    其余 train）保证 holdout 与 train 同分布；holdout_every<=1 或切不出 holdout 时退回全 in-sample
    （holdout=None）。
    xv/yv/counts_v = 视觉支（donor/target 视觉行 + 逐条行数，条数与文本腿一致）：同一套
    prompt 级切分、独立 ridge；**闸**：视觉行存在但 N_vis_train < d_source = 欠定，显式拒
    （不静默产出死记硬背的 key）。返回报告 dict（train/holdout token 数、两档 contrast、
    落点；视觉支存在时另报一套）。
    """
    x = x.detach().cpu()
    y = y.detach().cpu()
    n_prompts = len(counts)

    def row_mask(pred, total, cts):
        m = torch.zeros(total, dtype=torch.bool)
        start = 0
        for i, c in enumerate(cts):
            if pred(i):
                m[start:start + c] = True
            start += c
        return m

    holdout_idx = set(i for i in range(n_prompts) if holdout_every > 1 and i % holdout_every == 0)
    train_m = row_mask(lambda i: i not in holdout_idx, x.shape[0], counts)
    hold_m = row_mask(lambda i: i in holdout_idx, x.shape[0], counts)

    if not holdout_idx or hold_m.sum() == 0 or train_m.sum() == 0:
        weight, mu_x, mu_y = ridge_solve(x, y, lam=lam)          # 切不出 holdout：全 in-sample
        key = {"schema": plato.SCHEMA_RIDGE, "weight": weight, "mu_x": mu_x, "mu_y": mu_y}
        contrast_train = cosine_fidelity(apply_plato_key(x, key), y)
        contrast_hold, n_train, n_hold = None, int(x.shape[0]), 0
    else:
        weight, mu_x, mu_y = ridge_solve(x[train_m], y[train_m], lam=lam)
        key = {"schema": plato.SCHEMA_RIDGE, "weight": weight, "mu_x": mu_x, "mu_y": mu_y}
        contrast_train = cosine_fidelity(apply_plato_key(x[train_m], key), y[train_m])
        contrast_hold = cosine_fidelity(apply_plato_key(x[hold_m], key), y[hold_m])
        n_train, n_hold = int(train_m.sum()), int(hold_m.sum())

    # ---- 视觉支（语料带参考图条目时）：同一套 prompt 级切分、独立 ridge + 欠定闸 ----
    vision, meta_v, report_v = None, {}, {}
    if xv is not None and int(xv.shape[0]) > 0:
        xv, yv = xv.detach().cpu(), yv.detach().cpu()
        if xv.shape[1] != x.shape[1]:
            raise ValueError(f"视觉支 d_source {xv.shape[1]} != 文本支 {x.shape[1]}（同一发 donor）")
        if counts_v is None or len(counts_v) != n_prompts:
            raise ValueError("视觉支要 counts_v（逐条视觉行数，条数须与文本腿一致）")
        d_source_v = int(xv.shape[1])
        v_train_m = row_mask(lambda i: i not in holdout_idx, xv.shape[0], counts_v)
        v_hold_m = row_mask(lambda i: i in holdout_idx, xv.shape[0], counts_v)
        if int(v_train_m.sum()) < d_source_v:
            raise ValueError(
                f"视觉支欠定：N_vis_train={int(v_train_m.sum())} < d_source={d_source_v} —— "
                f"多加带参考图的条目（或更大几何），或去掉 reference_images 字段退回纯文本 key")
        wv, mvx, mvy = ridge_solve(xv[v_train_m], yv[v_train_m], lam=lam)
        key_v = {"schema": plato.SCHEMA_RIDGE, "weight": wv, "mu_x": mvx, "mu_y": mvy}
        c_v_train = cosine_fidelity(apply_plato_key(xv[v_train_m], key_v), yv[v_train_m])
        c_v_hold = (cosine_fidelity(apply_plato_key(xv[v_hold_m], key_v), yv[v_hold_m])
                    if int(v_hold_m.sum()) > 0 else None)
        vision = (wv, mvx, mvy)
        meta_v = {"vision_contrast_train": round(c_v_train, 6),
                  "vision_contrast_holdout": round(c_v_hold, 6) if c_v_hold is not None else "",
                  "n_vision_train_tokens": int(v_train_m.sum()),
                  "n_vision_holdout_tokens": int(v_hold_m.sum())}
        report_v = {"n_vision_tokens": int(xv.shape[0]),
                    "vision_contrast_train": round(c_v_train, 6),
                    "vision_contrast_holdout": round(c_v_hold, 6) if c_v_hold is not None else None,
                    "n_vision_train_tokens": int(v_train_m.sum()),
                    "n_vision_holdout_tokens": int(v_hold_m.sum())}

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(extra_metadata or {})
    meta.update({"contrast_train": round(contrast_train, 6),
                 "contrast_holdout": round(contrast_hold, 6) if contrast_hold is not None else "",
                 "n_train_tokens": n_train, "n_holdout_tokens": n_hold,
                 "holdout_every": holdout_every})
    meta.update(meta_v)
    save_plato_key(out, weight, mu_x, mu_y,
                   contrast=round(contrast_hold, 6) if contrast_hold is not None else round(contrast_train, 6),
                   dtype=save_dtype, extra_metadata=meta, vision=vision)
    report = {"out": str(out), "n_prompts": n_prompts,
              "n_train_tokens": n_train, "n_holdout_tokens": n_hold,
              "d_source": int(x.shape[1]), "d_target": int(y.shape[1]), "lambda": lam,
              "contrast_train": round(contrast_train, 6),
              "contrast_holdout": round(contrast_hold, 6) if contrast_hold is not None else None,
              "holdout_every": holdout_every,
              "save_dtype": str(save_dtype).replace("torch.", "")}
    report.update(report_v)
    return report


def _ram_avail_gb():
    """可用物理内存（GlobalMemoryStatusEx，与 gpu_window 的 ram_status_gb 同源）；取不到给 None。"""
    try:
        import ctypes

        class _S(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = _S()
        st.dwLength = ctypes.sizeof(_S)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return None
        return round(st.ullAvailPhys / 2 ** 30, 2)
    except Exception:  # noqa: BLE001 - 取证口，取不到不砸标定
        return None


def collect_hiddens(donor_path, target_path, entries, device="cuda", tokenizer_path=None,
                    rope_theta=5_000_000.0, log=print):
    """生产口径收 hidden，**sequential**（target 全编完->释放->donor 全编），峰值 RAM = target 一档。

    target = 32B TE **int8 码直挂**（`load_te_full(quant="int8")`，常驻 ~24 GiB、免 bf16 的 48 GiB）
    + 逐层流式上卡（`attach_te_streaming`）+ `build_presentation`/`encode_presentation`（第 50 层
    未归一化 hidden）—— 与生产 `text_embeds` 同源，标定数值对齐 DiT 真实吃的条件。
    donor = `load_donor_full` 整模（visual + language_model，bf16 反量化）+ 逐层流式 + 同一套
    `encode_presentation`（末层 hidden）。带参考图的条目走视觉支：`reference_pixels`（短边 512）
    -> `patchify_image` -> `build_presentation`（视觉块 tag=0），两塔吃同一份像素表/同一份 ids，
    行对齐由构造保证 + 逐条 ids/行数校验；两塔 patchify 几何必须全同（`check_vision_geometry`）。

    **必须在 GPU 窗内跑**（gpu_window.py）：显存由窗腾、跑完恢复；运行中不与 Strata 会话交互。
    返回 (x_text, y_text, counts_text, x_vis, y_vis, counts_vis)：x/y 为 [N, d] CPU float32，
    counts[i] = 第 i 条的 token 行数（供 holdout 按 prompt 切分）；语料无参考图条目时
    视觉组为 (None, None, None)。
    """
    import gc

    from neolab.parts.h3 import te
    from neolab.parts.h3.visual import (attach_te_streaming, build_presentation,
                                        check_vision_geometry, donor_vision_cfg,
                                        encode_presentation, load_donor_full, load_te_full,
                                        patchify_image, reference_pixels, vision_cfg_from_path)

    tokenizer = te.load_tokenizer(tokenizer_path)
    n = len(entries)
    if n == 0:
        raise SystemExit("语料为空：没有可收的条目")

    # 几何校验（行对齐前提）+ merge 尺寸（视觉块 token 数口径）
    t_vision = vision_cfg_from_path(target_path)
    d_vision = donor_vision_cfg(donor_path)
    check_vision_geometry(t_vision, d_vision)
    merge_size = int(t_vision["spatial_merge_size"])

    def entry_pixels(entry):
        """参考图 -> (pixel_values 行表, grids)；无参考图 = (None, [])。逐条重算（确定性，两腿同一份）。"""
        if not entry["images"]:
            return None, []
        flats, grids = [], []
        for img in entry["images"]:
            flat, grid = patchify_image(reference_pixels(img), t_vision)
            flats.append(flat)
            grids.append(grid)
        return torch.cat(flats, dim=0), grids

    # ---- 腿 1：target（int8 直挂 ~24GiB 常驻，逐层流式，encode_presentation 第 50 层）----
    log(f"[calib] target int8 装载: {target_path}  (RAM avail={_ram_avail_gb()}GB)")
    target, tstats = load_te_full(target_path, device="cpu", dtype=torch.bfloat16, quant="int8")
    attach_te_streaming(target, device=device, buffer_device="cpu")
    te_layer = int(te.te_meta(target_path)["num_hidden_layers"])
    log(f"[calib] target 就绪: quant={tstats['quant']} int8_codes={tstats['int8_weights']} "
        f"layer={te_layer}  (RAM avail={_ram_avail_gb()}GB)")

    ys, ids_per_entry, tags_per_entry = [], [], []
    for i, entry in enumerate(entries):
        pixel_values, grids = entry_pixels(entry)
        ids, tags = build_presentation(tokenizer, entry["text"], grids, merge_size)
        if not ids:
            ids, tags = [151643], [1]        # 空 prompt 兜底（与 encode_prompt 同口径）
        grid_thw = torch.tensor(grids, dtype=torch.long) if grids else None
        hidden = encode_presentation(target, tokenizer, ids, pixel_values, grid_thw,
                                     te_layer, device, torch.bfloat16)
        h = hidden[0].detach().float().cpu()               # [N, 5120]
        if h.shape[0] != len(ids):
            raise RuntimeError(f"target 行数不齐 @条目 {i}: hidden {h.shape[0]} vs ids {len(ids)}")
        if len(tags) != len(ids):
            raise RuntimeError(f"target tags/ids 不齐 @条目 {i}: {len(tags)} vs {len(ids)}")
        ys.append(h)
        ids_per_entry.append(ids)
        tags_per_entry.append(tags)
        if (i + 1) % 8 == 0 or i + 1 == n:
            n_vis = sum(1 for t in tags if t == 0)
            log(f"[calib] target 编码 {i + 1}/{n}（视觉行 {n_vis}）  (RAM avail={_ram_avail_gb()}GB)")
    y = torch.cat(ys, dim=0)
    del target, ys
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log(f"[calib] target 已释放  (RAM avail={_ram_avail_gb()}GB)")

    # ---- 腿 2：donor（整模 bf16 反量化，逐层流式，encode_presentation 末层 hidden）----
    log(f"[calib] donor 整模装载: {donor_path}  (RAM avail={_ram_avail_gb()}GB)")
    donor, dstats = load_donor_full(donor_path, device="cpu", dtype=torch.bfloat16,
                                    rope_theta=rope_theta)
    attach_te_streaming(donor, device=device, buffer_device="cpu")
    donor_layer = int(dstats["num_layers"])
    log(f"[calib] donor 就绪: d_source={dstats['d_source']} layers={donor_layer}  "
        f"(RAM avail={_ram_avail_gb()}GB)")

    xs = []
    for i, entry in enumerate(entries):
        pixel_values, grids = entry_pixels(entry)
        ids, tags = build_presentation(tokenizer, entry["text"], grids, merge_size)
        if not ids:
            ids, tags = [151643], [1]
        if ids != ids_per_entry[i]:
            raise RuntimeError(f"donor/target token 不齐 @条目 {i}: "
                               f"{ids[:8]} vs {ids_per_entry[i][:8]}")
        grid_thw = torch.tensor(grids, dtype=torch.long) if grids else None
        hidden = encode_presentation(donor, tokenizer, ids, pixel_values, grid_thw,
                                     donor_layer, device, torch.bfloat16)
        h = hidden[0].detach().float().cpu()               # [N, d_source]
        if h.shape[0] != len(ids):
            raise RuntimeError(f"donor 行数不齐 @条目 {i}: hidden {h.shape[0]} vs ids {len(ids)}")
        xs.append(h)
        if (i + 1) % 8 == 0 or i + 1 == n:
            log(f"[calib] donor 编码 {i + 1}/{n}  (RAM avail={_ram_avail_gb()}GB)")
    x = torch.cat(xs, dim=0)
    del donor, xs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log(f"[calib] donor 已释放  (RAM avail={_ram_avail_gb()}GB)")

    # ---- 按模态拆行：tag==0（视觉块）-> 视觉支，其余 -> 文本支 ----
    counts_text = [sum(1 for t in tags if t != 0) for tags in tags_per_entry]
    counts_vis = [sum(1 for t in tags if t == 0) for tags in tags_per_entry]
    if not any(counts_vis):
        return x, y, counts_text, None, None, None
    is_vis = torch.tensor([t == 0 for tags in tags_per_entry for t in tags])
    if int(is_vis.shape[0]) != int(x.shape[0]) or int(is_vis.shape[0]) != int(y.shape[0]):
        raise RuntimeError(f"tags 总行数 {int(is_vis.shape[0])} != hidden 行数 x{int(x.shape[0])} "
                           f"y{int(y.shape[0])}")
    return x[~is_vis], y[~is_vis], counts_text, x[is_vis], y[is_vis], counts_vis


_REF_LINE = re.compile(r"^\s*reference_images\s*:\s*(.+?)\s*$", re.IGNORECASE)


def _load_prompts(args):
    """语料 -> entries：[{"text": str, "images": [Path, ...]}, ...]。

    分隔档模式（`---`/`===` 分条）：条内多行整体拼接；`reference_images:` 行是参考图字段
    （`;`/`,` 分隔路径，相对路径按语料文件所在目录解析），**不进 prompt 文本**。
    行模式（无分隔行）= 一行一条（兼容旧起步集），无参考图。
    图文件在场性先验（缺图在收数前显式退，不等 GPU 跑一半才炸）。
    """
    if args.prompts:
        base_dir = Path(args.prompts).resolve().parent
        raw = Path(args.prompts).read_text(encoding="utf-8")
        lines = raw.splitlines()
        # 分隔行（只含 --- 或 ===）分档；档内换行保留（H3 三字段提示词是多行的）。
        # 无分隔行 = 行模式（一行一条，兼容旧起步集）。
        has_delim = any(ln.strip() in ("---", "===") for ln in lines)
        if has_delim:
            blocks, cur = [], []
            for ln in lines:
                if ln.strip() in ("---", "==="):
                    blocks.append(cur)
                    cur = []
                else:
                    cur.append(ln)
            blocks.append(cur)
        else:
            blocks = [[ln] for ln in lines if ln.strip()]
        entries = []
        for block in blocks:
            text_lines, images = [], []
            for ln in block:
                m = _REF_LINE.match(ln)
                if m:
                    for part in re.split(r"[;,]", m.group(1)):
                        part = part.strip().strip("\"'")
                        if not part:
                            continue
                        p = Path(part)
                        images.append(p if p.is_absolute() else base_dir / p)
                else:
                    text_lines.append(ln)
            text = "\n".join(text_lines).strip()
            if text or images:
                entries.append({"text": text, "images": images})
        missing = [str(p) for e in entries for p in e["images"] if not p.is_file()]
        if missing:
            raise SystemExit(f"语料参考图缺件（相对路径按语料目录解析）：{missing[:5]}")
        return entries
    if args.prompt:
        return [{"text": p, "images": []} for p in args.prompt]
    raise SystemExit("要 --prompts <文件>（一行一条，或 === 分隔的多行块 + 可选 reference_images: 行）"
                     "或 --prompt（可重复）")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Plato Key 标定（donor -> H3 5120-d 条件空间 ridge 投影，"
                                             "文本支 + 可选视觉支）")
    ap.add_argument("--donor", help="donor 条件器 safetensors（Qwen3-VL 4B/8B，整模：带 model.visual.*）")
    ap.add_argument("--target", default=None, help="target 条件器（缺省 = te.TE_PATH，即 H3 32B TE）")
    ap.add_argument("--prompts", help="标定语料文件（一行一条，或 === 分条 + 可选 reference_images: 行；"
                                      "严格 held-out）")
    ap.add_argument("--prompt", action="append", default=None, help="单条 prompt（可重复）")
    ap.add_argument("--tokenizer", default=None, help="tokenizer 目录（缺省走 te.TOKENIZER_CANDIDATES）")
    ap.add_argument("--out", required=True, help="key 落点 safetensors")
    ap.add_argument("--lambda", dest="lam", type=float, default=1e-3, help="ridge Tikhonov 阻尼")
    ap.add_argument("--holdout-every", dest="holdout_every", type=int, default=5,
                    help="交错 holdout 步长：i %% N==0 入 holdout（5≈20%%），<=1 = 不留（全 in-sample）")
    ap.add_argument("--save-hiddens", dest="save_hiddens", action="store_true",
                    help="把 X/Y/counts（视觉支另加 x_vis/y_vis/counts_vis）存到 <out>.hiddens.pt"
                         "（CPU 侧扫 lam/切分用，免再占 GPU）")
    ap.add_argument("--device", default="cuda", help="编码设备（GPU 路）")
    ap.add_argument("--rope-theta", dest="rope_theta", type=float, default=5_000_000.0,
                    help="donor rope_theta（header 给不出，落家族默认；标定时对 donor config 校一校）")
    ap.add_argument("--save-dtype", default="fp32", choices=("fp32", "fp16"), help="key 存储 dtype")
    ap.add_argument("--from-hiddens", nargs=2, metavar=("X", "Y"), default=None,
                    help="数学路：预抽取的 donor hidden [N,d_source] 与 target hidden [N,5120]（.pt），不装编码器")
    ap.add_argument("--vision-x", type=Path, default=None,
                    help="数学路：预抽取的视觉支 donor hidden [Nv,d_source]（与 --vision-y 成对）")
    ap.add_argument("--vision-y", type=Path, default=None,
                    help="数学路：预抽取的视觉支 target hidden [Nv,5120]（与 --vision-x 成对）")
    ap.add_argument("--from-snapshot", type=Path, default=None,
                    help="快照重解路：读 GPU 路 --save-hiddens 的产物（含 counts，holdout 切分可重跑，"
                         "扫 λ 用；视觉支在快照里就一并重解）")
    args = ap.parse_args(argv)

    save_dtype = torch.float32 if args.save_dtype == "fp32" else torch.float16

    modes = [bool(args.from_snapshot), bool(args.from_hiddens), bool(args.donor)]
    if sum(modes) > 1:
        ap.error("--from-snapshot / --from-hiddens / --donor（GPU 路）三条路互斥，挑一条")
    if not any(modes):
        ap.error("挑一条路：--donor（GPU 真标定）/ --from-hiddens（数学路）/ --from-snapshot（快照重解）")

    if args.from_snapshot:
        snap = torch.load(args.from_snapshot, map_location="cpu", weights_only=True)
        # donor/target 绑定跟着快照走（GPU 路落快照时记的就是可分发口径）；老快照没这两字段
        # 就产无绑定 key —— 装载侧显式拒，不装成有
        snap_meta = {"source": f"snapshot:{Path(args.from_snapshot).name}"}
        for field in ("donor", "target"):
            if snap.get(field):
                snap_meta[field] = record_meta_path(snap[field], registry.MODEL_ROOT)
        report = calibrate_holdout(snap["x"], snap["y"], snap["counts"], args.out,
                                   lam=args.lam, holdout_every=args.holdout_every,
                                   save_dtype=save_dtype,
                                   extra_metadata=snap_meta,
                                   xv=snap.get("x_vis"), yv=snap.get("y_vis"),
                                   counts_v=snap.get("counts_vis"))
        report["mode"] = "snapshot"
    elif args.from_hiddens:
        x_path, y_path = args.from_hiddens
        x = torch.load(x_path, map_location="cpu", weights_only=True)
        y = torch.load(y_path, map_location="cpu", weights_only=True)
        if (args.vision_x is None) != (args.vision_y is None):
            ap.error("--vision-x / --vision-y 要成对给")
        xv = torch.load(args.vision_x, map_location="cpu", weights_only=True) if args.vision_x else None
        yv = torch.load(args.vision_y, map_location="cpu", weights_only=True) if args.vision_y else None
        report = calibrate_and_save(x, y, args.out, lam=args.lam, save_dtype=save_dtype,
                                    extra_metadata={"source": "from-hiddens"}, xv=xv, yv=yv)
        report["mode"] = "math"
    else:
        entries = _load_prompts(args)
        target_path = _resolve_target(args.target)
        log = lambda m: print(m, file=sys.stderr, flush=True)  # 进度走 stderr，stdout 恒为末尾那份 JSON
        (x, y, counts, x_vis, y_vis,
         counts_vis) = collect_hiddens(args.donor, target_path, entries, args.device,
                                       tokenizer_path=args.tokenizer, rope_theta=args.rope_theta, log=log)
        # 元数据记可分发口径（模型根相对优先）：key 与快照换机器都还认得回 donor/target
        donor_meta = record_meta_path(_abs(args.donor), registry.MODEL_ROOT)
        target_meta = record_meta_path(_abs(target_path), registry.MODEL_ROOT)
        if args.save_hiddens:
            hid_path = args.out + ".hiddens.pt"
            snap = {"x": x, "y": y, "counts": counts, "donor": donor_meta, "target": target_meta}
            if x_vis is not None:
                snap.update({"x_vis": x_vis, "y_vis": y_vis, "counts_vis": counts_vis})
            torch.save(snap, hid_path)
            vis_note = f" x_vis{tuple(x_vis.shape)}" if x_vis is not None else ""
            log(f"[calib] hidden 已存: {hid_path} (x{tuple(x.shape)} y{tuple(y.shape)}{vis_note})")
        report = calibrate_holdout(x, y, counts, args.out, lam=args.lam,
                                   holdout_every=args.holdout_every, save_dtype=save_dtype,
                                   extra_metadata={"donor": donor_meta, "target": target_meta},
                                   xv=x_vis, yv=y_vis, counts_v=counts_vis)
        report["mode"] = "gpu"

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())