"""pi-H3 DWD 像素精修 GPU 验收（Phase 2 T5）：同进程多腿共用一个会话。

会话复用纪律本身是判据之一：DWD 腿挂 adapter + refiner → 之后不带 adapter 的基座腿
与 DWD 前逐位一致（零残留）。跑在显存窗口口径里：开跑前 `torch.cuda.mem_get_info`
空闲必须 >= 18000 MiB（门禁只认 torch，nvidia-smi 虚高只作附注）；Strata 不在跑时
卡本来就是空的，无从卸载/恢复，窗口状态如实落 report。

腿表（每腿独立 try，单腿失败不终止全表；判据全落 reports/dwd_accept.json）：
  base_pre    simple@4   480x256 x22   pruned 基座无 adapter（DWD 腿之前）—— 零残留对照基线
  dwd4        pi_flow@4  768x1344 x124 DWD 4step adapter —— 主验收（采样 + refiner 解码全链路，
                  mp4 + sidecar + decode_meta.dwd 账）
  dwd4rep     pi_flow@4  768x1344 x124 与 dwd4 同 seed 同参 —— latent 逐位确定性判据
  dwd2        pi_flow@2  480x256 x56   DWD 2step adapter（2 步口径）
  dwd_anchor  pi_flow@4  480x256 x56   DWD 4step + 首帧锚点 —— 锚点保持（新容差：
                  DWD 解码器 != VAE 解码器，Phase 1 判据数值不可搬，只记录不设阈值）
  dwd_anchor0 pi_flow@4  480x256 x56   无锚点对照腿 —— 锚点增益对账（记录）
  base_post   simple@4   480x256 x22   pruned 基座无 adapter（所有 DWD 腿之后、同一份会话
                  缓存）—— 与 base_pre 逐位同 + adapter 空账 + decode_meta 无 dwd = 零残留
  d7_reject   --                      DWD adapter + upscale>0 —— 必须显式拒 request_invalid
                  （D7：装载前拒，不白装几十 GB 权重；不出片）

硬校验（Phase 1 pi_h3_accept.py 同口径 + DWD 新增）：
  1 video_stats：非平坦 / 非静止 / 非静音（核心三条 + 音轨）；
  2 sigmas_video == pi_flow 黄金表（4step [1, 30/31, 0.9, 2/3, 0]；2step [1, 6/7, 0]）；
  3 DWD adapter 账 == {lora:138, overrides:73, dwd.module_keys:107, capture_hooks:1, scale:1.0}
    （138 = 46 LoRA 块 x 3 挂点；73 = 7 根级 + 46 lora 块 adaln.weight + 4x5 覆盖块整权重；
     107 = dwd_norm_out x2 + refiner x105；合计 456 键全入账）；base 腿空账；
  4 first_step_bitwise（dwd4 / dwd4rep / dwd2 开双前向自检）；
  5 逐位确定性：dwd4rep 与 dwd4 的 latent 逐位同；
  6 零残留：base_post 与 base_pre 的 latent 逐位同 + adapter 空账 + decode_meta 无 dwd 键；
  7 显存：dwd4 peak_bytes <= 22 GiB（物理上限）；对 Phase 1 pi4 参照（17054 MiB 峰值 /
    稳态 16.56 s/步）记录比值，参照只落账不设阈值；
  8 D7 拒绝：d7_reject 必须 EngineError(request_invalid) 且消息含 D7，不得出片；
  9 锚点（记录不设阈值）：dwd_anchor / dwd_anchor0 首帧对锚点像素 delta 与增益落账，
    容差实测后定（Phase 1 的 4 步不收敛是已知限制，DWD 解码器另一口径）。

FFN 分块开关对照腿不入表：ffn_chunk_tokens 是 build 期参数（缺省 32768），未暴露
请求级开关，端到端对照无入口（计划 T5 腿 6「若窗口允许」→ 记 skipped，见 report）。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from neolab.core.api import EngineAPI                            # noqa: E402
from neolab.errors import EngineError                            # noqa: E402
from neolab.families.minimaxh3 import anchor_raw_pixels          # noqa: E402

OUT_ROOT = ROOT / "reports" / "samples"
REPORT = ROOT / "reports" / "dwd_accept.json"

DIT_PRUNED = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
ADAPTER_DWD_4 = "pi_h3_1_5_4step_dwd_adapter.safetensors"
ADAPTER_DWD_2 = "pi_h3_1_5_2step_dwd_adapter.safetensors"
ANCHOR = str(ROOT / "data" / "ref_style_a.png")

P0 = "a portrait of an elderly woman with silver hair, warm window light, shot on 85mm"
# 主验收腿用 H3 格式 detailed prompt（与 Phase 1 pi4 同一条，峰值/步时可对照）
P1 = ("Cinematic close-up of an elderly woodcraft artisan carving a wooden bowl in a "
      "sunlit workshop. Slow dolly-in from a medium shot to his weathered hands; shallow "
      "depth of field, warm amber light through a dusty window, 35mm film look. "
      "Ambient sound: rhythmic chisel strikes, wood shavings falling softly, a low wind "
      "outside. No music.")

GOLDEN_4 = [1.0, 30 / 31, 0.9, 2 / 3, 0.0]
GOLDEN_2 = [1.0, 6 / 7, 0.0]
# DWD adapter 账（456 键全入账；推导见模块 docstring 判据 3）
DWD_LORA, DWD_OVERRIDES, DWD_MODULE_KEYS = 138, 73, 107
PEAK_LIMIT_BYTES = 22 * 2 ** 30
MIN_FREE_MIB = 18000            # 开窗判据（与 gpu_window 缺省同档；只认 torch 读数）
PHASE1_PI4_PEAK_MIB = 17054     # Phase 1 参照：pi4 峰值（reports/h3/pi_h3.md）
PHASE1_PI4_STEADY_S = 16.56     # Phase 1 参照：pi4 稳态 s/步（步 2–4 均值）


def read_mp4_frames(path):
    import av
    with av.open(str(path)) as container:
        return np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])


def mean_abs_video_diff(a, b):
    return float(abs(a.astype("int32") - b.astype("int32")).mean())


def latents_equal(pa, pb):
    a, b = torch.load(pa, map_location="cpu"), torch.load(pb, map_location="cpu")
    return bool(torch.equal(a["video_rows"], b["video_rows"])
                and torch.equal(a["audio_rows"], b["audio_rows"])
                and a["meta"] == b["meta"] and a["sigmas_video"] == b["sigmas_video"]
                and a["sigmas_audio"] == b["sigmas_audio"])


def sigmas_close(got, golden, tol=2e-6):
    return len(got) == len(golden) and all(abs(g - w) <= tol for g, w in zip(got, golden))


def steady_step_seconds(step_seconds):
    """稳态 s/步 = 去掉首步（含编译 warmup）的均值；与 Phase 1 报告口径一致。"""
    tail = list(step_seconds)[1:]
    return round(float(np.mean(tail)), 3) if tail else None


def base_payload(api_models, **over):
    p = {"family": "minimax_h3", "models": dict(api_models), "quant": "int8",
         "audio": True, "check_determinism": False}
    p.update(over)
    return p


def leg_base_pre(api):
    return api.run_video(base_payload({"dit": DIT_PRUNED}, prompt=P0, scheduler="simple",
                                       steps=4, width=480, height=256, frames=22, seed=0,
                                       out_prefix="dwd_base_pre"))


def leg_dwd4(api):
    return api.run_video(base_payload({"dit": DIT_PRUNED, "adapter": ADAPTER_DWD_4},
                                       prompt=P1, scheduler="pi_flow", steps=4,
                                       width=768, height=1344, frames=124, seed=0,
                                       check_determinism=True, out_prefix="dwd_dwd4"))


def leg_dwd4rep(api):
    return api.run_video(base_payload({"dit": DIT_PRUNED, "adapter": ADAPTER_DWD_4},
                                       prompt=P1, scheduler="pi_flow", steps=4,
                                       width=768, height=1344, frames=124, seed=0,
                                       check_determinism=True, out_prefix="dwd_dwd4rep"))


def leg_dwd2(api):
    return api.run_video(base_payload({"dit": DIT_PRUNED, "adapter": ADAPTER_DWD_2},
                                       prompt=P0, scheduler="pi_flow", steps=2,
                                       width=480, height=256, frames=56, seed=0,
                                       check_determinism=True, out_prefix="dwd_dwd2"))


def leg_dwd_anchor(api, use_anchor=True):
    return api.run_video(base_payload({"dit": DIT_PRUNED, "adapter": ADAPTER_DWD_4},
                                       prompt=P0, scheduler="pi_flow", steps=4,
                                       width=480, height=256, frames=56, seed=0,
                                       first_frame=ANCHOR if use_anchor else "",
                                       out_prefix="dwd_anchor" if use_anchor
                                       else "dwd_anchor0"))


def leg_base_post(api):
    return api.run_video(base_payload({"dit": DIT_PRUNED}, prompt=P0, scheduler="simple",
                                       steps=4, width=480, height=256, frames=22, seed=0,
                                       out_prefix="dwd_base_post"))


def leg_d7_reject(api):
    """D7 拒绝腿：DWD adapter + upscale>0 必须装载前显式拒（不出片、不白装权重）。

    返回 (被拒, 细节)；跑通了 = 判据失败。"""
    try:
        api.run_video(base_payload({"dit": DIT_PRUNED, "adapter": ADAPTER_DWD_4},
                                   prompt=P0, scheduler="pi_flow", steps=4,
                                   width=480, height=256, frames=56, seed=0,
                                   upscale=2.0, out_prefix="dwd_d7_reject"))
    except EngineError as exc:
        code = getattr(exc, "code", "")
        return code == "request_invalid" and "D7" in str(exc), f"{code}: {exc}"
    except Exception as exc:                      # 别的异常 = 没走到 D7 判据，也算失败
        return False, f"{type(exc).__name__}: {exc}"
    return False, "未被拒——DWD + upscale 跑通了，D7 判据失败"


LEGS = {"base_pre": leg_base_pre, "dwd4": leg_dwd4, "dwd4rep": leg_dwd4rep,
        "dwd2": leg_dwd2, "dwd_anchor": lambda a: leg_dwd_anchor(a, True),
        "dwd_anchor0": lambda a: leg_dwd_anchor(a, False),
        "base_post": leg_base_post, "d7_reject": leg_d7_reject}
# 腿序 = 装载账最优 + 判据序：base_pre 先冷装载（pruned DiT/TE/VAE 一次），DWD 腿全吃
# 同一份会话缓存；base_post 在所有 DWD 腿之后证零残留；d7_reject 装载前拒、零成本压轴。
DEFAULT_ORDER = ["base_pre", "dwd4", "dwd4rep", "dwd2", "dwd_anchor", "dwd_anchor0",
                 "base_post", "d7_reject"]
DWD_LEGS = ("dwd4", "dwd4rep", "dwd2", "dwd_anchor", "dwd_anchor0")


def main():
    argv = sys.argv[1:]
    only = None
    for a in argv:
        if a.startswith("--only="):
            only = [x.strip() for x in a.split("=", 1)[1].split(",") if x.strip()]
    order = only or DEFAULT_ORDER
    unknown = [x for x in order if x not in LEGS]
    if unknown:
        raise SystemExit(f"未知腿：{unknown}（可选 {sorted(LEGS)}）")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise SystemExit("验收腿必须在 CUDA 上跑（显存窗口内）")
    free = torch.cuda.mem_get_info()[0]
    free_mib = free // 2 ** 20
    if free_mib < MIN_FREE_MIB:
        raise SystemExit(f"显存窗口不满足：torch free={free_mib}MiB < {MIN_FREE_MIB}MiB"
                         "（先开 gpu_window 或清卡；nvidia-smi 读数不作判据）")
    print(f"[dwd] device=cuda vram_free={free_mib}MiB legs={order}", flush=True)

    api = EngineAPI(device=device, out_root=OUT_ROOT)
    rep = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "legs_order": order,
           "vram_free_mib_at_start": free_mib, "min_free_mib": MIN_FREE_MIB,
           "window": {"strata_control_port": "down（8080 无服务，卡空、无从卸载/恢复；"
                                            "门禁只认 torch.cuda.mem_get_info）"},
           "torch": torch.__version__, "legs": {}}
    ran = {}

    for name in order:
        t0 = time.perf_counter()
        try:
            res = LEGS[name](api)
        except Exception as exc:                      # 单腿失败不终止全表（诊断落账）
            code = getattr(exc, "code", type(exc).__name__)
            rep["legs"][name] = {"ok": False, "error": f"{code}: {exc}"}
            print(f"[leg {name}] FAIL {code}: {exc}", flush=True)
            continue
        if name == "d7_reject":
            rejected, detail = res
            rep["legs"][name] = {"ok": bool(rejected), "rejected": bool(rejected),
                                 "detail": detail}
            print(f"[leg {name}] {'PASS' if rejected else 'FAIL'} {detail}", flush=True)
            continue
        m = res["metrics"]
        ran[name] = (m, read_mp4_frames(m["mp4"]), Path(m["mp4"]), Path(m["latents_pt"]))
        v = m["video"]
        stages = " ".join(f"{s['stage']}={s['reserved'] // 2**20}MiB"
                          for s in m["session"].get("stages", []))
        dwd = (m.get("decode_meta") or {}).get("dwd")
        rep["legs"][name] = {
            "ok": True, "mp4": m["mp4"], "mp4_bytes": m["mp4_bytes"],
            "latents_pt": m["latents_pt"], "grid": m["grid"], "tokens": m["tokens"],
            "scheduler": m["scheduler"], "steps": m["steps"],
            "sigmas_video": m["sigmas_video"], "sigmas_audio": m["sigmas_audio"],
            "adapter": m.get("adapter"), "lora": m.get("lora"),
            "variant": m.get("variant"), "quant": m.get("quant"),
            "mean_step_seconds": m["mean_step_seconds"],
            "steady_step_seconds": steady_step_seconds(m["step_seconds"]),
            "step_seconds": m["step_seconds"],
            "condition_seconds": m["condition_seconds"],
            "first_step_bitwise": m["first_step_bitwise"],
            "anchors": m.get("anchors"), "keyframe_noise": m.get("keyframe_noise"),
            "peak_bytes": m["peak_bytes"], "video": v, "decode_meta": m.get("decode_meta"),
            "dwd": dwd, "seconds": round(time.perf_counter() - t0, 2),
            "stages": stages}
        ad = m.get("adapter") or {}
        print(f"[leg {name}] {m['mean_step_seconds']}s/step peak={m['peak_bytes'] / 2**20:.0f}MiB "
              f"motion={v['motion']} rms={v['rms']} audio_rms={v['audio_rms']} "
              f"adapter={ad.get('file') or '-'}({ad.get('lora', 0)}/{ad.get('overrides', 0)}) "
              f"dwd_modules={(ad.get('dwd') or {}).get('module_keys', 0)} "
              f"decode_dwd_s={(dwd or {}).get('seconds', '-')} "
              f"bitwise={m['first_step_bitwise']} {stages}", flush=True)

    ok = {}
    # 1 出片判据（G5 三条 + 音轨）：跑成的出片腿全数复核
    ran_legs = [n for n in order if n in ran]
    expect_legs = [n for n in order if n != "d7_reject"]
    ok["all_ran"] = len(ran_legs) == len(expect_legs)
    ok["not_flat_static_silent"] = all(
        not ran[n][0]["video"]["flat"] and not ran[n][0]["video"]["static"]
        and not ran[n][0]["video"]["audio_silent"] for n in ran_legs)
    # 2 sigma 黄金表（pi_flow 真机对拍）
    ok["sigmas_golden"] = all(
        sigmas_close(ran[n][0]["sigmas_video"], GOLDEN_4 if ran[n][0]["steps"] == 4 else GOLDEN_2)
        for n in ran_legs if ran[n][0]["scheduler"] == "pi_flow")
    # 3 DWD adapter 账（456 键全入账）+ base 腿空账
    def dwd_accounting(n):
        ad = ran[n][0].get("adapter") or {}
        d = ad.get("dwd") or {}
        return (ad.get("file") in (ADAPTER_DWD_4, ADAPTER_DWD_2)
                and ad.get("lora") == DWD_LORA and ad.get("overrides") == DWD_OVERRIDES
                and ad.get("scale") == 1.0 and d.get("module_keys") == DWD_MODULE_KEYS
                and d.get("capture_hooks") == 1)

    def base_empty(n):
        ad = ran[n][0].get("adapter") or {}
        lora = ran[n][0].get("lora") or {}
        return not ad.get("file") and int(lora.get("targets", 0)) == 0

    ok["dwd_adapter_accounting"] = all(dwd_accounting(n) for n in DWD_LEGS if n in ran)
    ok["base_adapter_empty"] = all(base_empty(n) for n in ("base_pre", "base_post") if n in ran)
    # 4 首步双前向
    ok["bitwise_first_step"] = all(ran[n][0]["first_step_bitwise"] is True
                                   for n in ("dwd4", "dwd4rep", "dwd2") if n in ran)
    # 5 逐位确定性：dwd4rep == dwd4
    if "dwd4" in ran and "dwd4rep" in ran:
        ok["bitwise_reproducible"] = latents_equal(ran["dwd4"][3], ran["dwd4rep"][3])
    # 6 零残留：base_post == base_pre（latent 逐位）+ 空账 + decode_meta 无 dwd 键
    if "base_pre" in ran and "base_post" in ran:
        dm_post = ran["base_post"][0].get("decode_meta") or {}
        ok["zero_residue"] = (latents_equal(ran["base_pre"][3], ran["base_post"][3])
                              and base_empty("base_post") and "dwd" not in dm_post)
    # 7 显存上限（dwd4 主腿）+ Phase 1 参照落账
    if "dwd4" in ran:
        peak_mib = ran["dwd4"][0]["peak_bytes"] // 2 ** 20
        steady = rep["legs"]["dwd4"].get("steady_step_seconds")
        rep["refs"] = {"phase1_pi4_peak_mib": PHASE1_PI4_PEAK_MIB,
                       "phase1_pi4_steady_s": PHASE1_PI4_STEADY_S,
                       "dwd4_peak_mib": peak_mib, "dwd4_steady_s": steady,
                       "peak_ratio_vs_phase1": round(peak_mib / PHASE1_PI4_PEAK_MIB, 3),
                       "steady_ratio_vs_phase1": (round(steady / PHASE1_PI4_STEADY_S, 3)
                                                  if steady else None),
                       "ffn_chunk_toggle_leg": "skipped（build 期参数未暴露请求级开关）"}
        ok["peak_within_22g"] = ran["dwd4"][0]["peak_bytes"] <= PEAK_LIMIT_BYTES
    # 8 D7 拒绝腿（装载前显式拒）
    ok["d7_rejected"] = rep["legs"].get("d7_reject", {}).get("ok") is True
    # 9 锚点（记录不设阈值；DWD 解码器口径，容差实测后定）
    if "dwd_anchor" in ran and "dwd_anchor0" in ran:
        tgt = (anchor_raw_pixels(ANCHOR, 256, 480, "first")[0, :, 0]
               .permute(1, 2, 0).numpy() * 255).astype("int32")
        d1 = float(abs(ran["dwd_anchor"][1][0].astype("int32") - tgt).mean())
        d2 = float(abs(ran["dwd_anchor0"][1][0].astype("int32") - tgt).mean())
        rep["anchor_first_frame_delta"] = round(d1, 3)
        rep["noanchor_first_frame_delta"] = round(d2, 3)
        rep["anchor_gain"] = round(d2 - d1, 3)
        rep["anchor_note"] = ("记录不设阈值：Phase 1 已证 4 步蒸馏不收敛到锚点像素"
                              "（gain=-13.9 为已知限制）；DWD 解码器 != VAE 解码器，"
                              "首帧几何（period=5 修剪）另账——容差实测后定")
        ok["anchor_recorded"] = True

    rep["ok"] = ok
    rep["pass"] = all(ok.values()) and ok["all_ran"]
    REPORT.write_text(json.dumps(rep, ensure_ascii=False, indent=2, default=str),
                      encoding="utf-8")
    print(f"\n[OVERALL] {'PASS' if rep['pass'] else 'FAIL'} {ok} -> {REPORT}", flush=True)
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())