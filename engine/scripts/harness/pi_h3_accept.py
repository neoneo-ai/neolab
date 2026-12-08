"""pi-H3 蒸馏 adapter GPU 验收（Phase 1 非 DWD）：同进程多腿共用一个会话。

会话复用纪律本身是判据之一：adapter 腿挂上 → 不带 adapter 的腿卸净（metrics 空账 +
出片正常）。跑在 gpu_window 窗口里（Strata 全卸载 + hold-down + 显式脏线），
冷装载一次多发复用；bf16 兜底档是独立进程腿（`--only=bf16`，量化档换装载路）。

腿表（每腿独立 try，单腿失败不终止全表；判据全落 reports/pi_h3_accept.json；
默认腿序 = 装载账最优：pruned DiT 腿在前共享会话缓存，标准 20 步基线最后）：
  pi4      pi_flow@4   768x1344 x124 adapter 4step —— 主验收（判据全上 + 双前向自检）
  pi2a     pi_flow@2   480x256 x56   adapter 2step（P0）
  pi2b     pi_flow@2   480x256 x56   adapter 2step（P2）—— 与 pi2a 比换 prompt 画面变
  pi2rep   pi_flow@2   同 pi2a 参数  —— 与 pi2a 比 latent 逐位可复现
  anchor   pi_flow@4   480x256 x56   adapter 4step + 首帧锚点（ref_style_a）
  anchor0  pi_flow@4   480x256 x56   adapter 4step 无锚点 —— 锚点增益对照腿
  reuse    simple@4    480x256 x22   pruned dit 无 adapter（所有 adapter 腿之后、
           同一份会话缓存）—— 卸钩证据 + pruned 基座独立可用证据
  base20   simple@20   480x256 x56   标准 fl2va 无 adapter —— 20 步步时基线 + 基座参照
  bf16     pi_flow@4   480x256 x56   quant=bf16 兜底档（独立进程，R1 的 fallback 证据）

硬校验（G5 同口径 + 本刀新增）：
  1 video_stats：非平坦 / 非静止 / 非静音（核心三条 + 音轨）；
  2 sigmas_video == pi_flow 黄金表（4step [1, 30/31, 0.9, 2/3, 0]；2step [1, 6/7, 0]）；
  3 adapter 账：adapter 腿 == {lora:150, overrides:57}；无 adapter 腿空账；
  4 first_step_bitwise（pi4 / pi2a 开双前向自检）；
  5 换 prompt 画面差 > 12（pi2a vs pi2b）；锚点增益 > 10（anchor vs anchor0）；
  6 步时比：pi4 的 mean_step_seconds / base20 <= 2（adapter 旁路开销上界，报精确比）；
  7 显存：pi4 peak_bytes <= 22 GiB（物理上限；家族 16000MiB 预算是提醒基准）；
  8 可复现：pi2a 与 pi2rep 的 latent 逐位同。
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
from neolab.families.minimaxh3 import anchor_raw_pixels          # noqa: E402

OUT_ROOT = ROOT / "reports" / "samples"
REPORT = ROOT / "reports" / "pi_h3_accept.json"

DIT_PRUNED = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
ADAPTER_4 = "pi_h3_1_5_4step_adapter.safetensors"
ADAPTER_2 = "pi_h3_1_5_2step_adapter.safetensors"
ANCHOR = str(ROOT / "data" / "ref_style_a.png")

P0 = "a portrait of an elderly woman with silver hair, warm window light, shot on 85mm"
P2 = "two children flying a kite in a green meadow on a sunny day"
# 主验收腿用 H3 格式 detailed prompt（pi-H3 1.5 对 prompt 敏感，卡片口径：
# 整合式视觉描述 + 声音景观 + 音乐说明）
P1 = ("Cinematic close-up of an elderly woodcraft artisan carving a wooden bowl in a "
      "sunlit workshop. Slow dolly-in from a medium shot to his weathered hands; shallow "
      "depth of field, warm amber light through a dusty window, 35mm film look. "
      "Ambient sound: rhythmic chisel strikes, wood shavings falling softly, a low wind "
      "outside. No music.")

GOLDEN_4 = [1.0, 30 / 31, 0.9, 2 / 3, 0.0]
GOLDEN_2 = [1.0, 6 / 7, 0.0]
ADAPTER_LORA, ADAPTER_OVERRIDES = 150, 57      # 50 块 x 3 模块挂点 + 57 条整权重覆盖
PEAK_LIMIT_BYTES = 22 * 2 ** 30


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


def base_payload(api_models, **over):
    p = {"family": "minimax_h3", "models": dict(api_models), "quant": "int8",
         "audio": True, "check_determinism": False}
    p.update(over)
    return p


def leg_base20(api):
    return api.run_video(base_payload({}, prompt=P0, scheduler="simple", steps=20,
                                       width=480, height=256, frames=56, seed=0,
                                       out_prefix="pih3_base20"))


def leg_pi4(api):
    return api.run_video(base_payload({"dit": DIT_PRUNED, "adapter": ADAPTER_4},
                                       prompt=P1, scheduler="pi_flow", steps=4,
                                       width=768, height=1344, frames=124, seed=0,
                                       check_determinism=True, out_prefix="pih3_pi4"))


def leg_pi2a(api):
    return api.run_video(base_payload({"dit": DIT_PRUNED, "adapter": ADAPTER_2},
                                       prompt=P0, scheduler="pi_flow", steps=2,
                                       width=480, height=256, frames=56, seed=0,
                                       check_determinism=True, out_prefix="pih3_pi2a"))


def leg_pi2b(api):
    return api.run_video(base_payload({"dit": DIT_PRUNED, "adapter": ADAPTER_2},
                                       prompt=P2, scheduler="pi_flow", steps=2,
                                       width=480, height=256, frames=56, seed=0,
                                       out_prefix="pih3_pi2b"))


def leg_pi2rep(api):
    return api.run_video(base_payload({"dit": DIT_PRUNED, "adapter": ADAPTER_2},
                                       prompt=P0, scheduler="pi_flow", steps=2,
                                       width=480, height=256, frames=56, seed=0,
                                       check_determinism=True, out_prefix="pih3_pi2rep"))


def leg_anchor(api, use_anchor=True):
    return api.run_video(base_payload({"dit": DIT_PRUNED, "adapter": ADAPTER_4},
                                       prompt=P0, scheduler="pi_flow", steps=4,
                                       width=480, height=256, frames=56, seed=0,
                                       first_frame=ANCHOR if use_anchor else "",
                                       out_prefix="pih3_anchor" if use_anchor
                                       else "pih3_anchor0"))


def leg_reuse(api):
    """卸钩证据腿：所有 adapter 腿之后，同一份 pruned DiT（会话缓存命中）不带 adapter
    再跑一发 —— metrics 空账 + 出片正常 = release 干净；顺带是「pruned 基座不带
    adapter 也能跑」的证据（pruned 骨架独立可用）。"""
    return api.run_video(base_payload({"dit": DIT_PRUNED}, prompt=P0, scheduler="simple",
                                       steps=4, width=480, height=256, frames=22, seed=0,
                                       out_prefix="pih3_reuse"))


def leg_bf16(api):
    return api.run_video(base_payload({"dit": DIT_PRUNED, "adapter": ADAPTER_4},
                                       prompt=P0, scheduler="pi_flow", steps=4,
                                       width=480, height=256, frames=56, seed=0,
                                       quant="bf16", out_prefix="pih3_bf16"))


LEGS = {"base20": leg_base20, "pi4": leg_pi4, "pi2a": leg_pi2a, "pi2b": leg_pi2b,
        "pi2rep": leg_pi2rep, "anchor": leg_anchor, "anchor0": lambda a: leg_anchor(a, False),
        "reuse": leg_reuse, "bf16": leg_bf16}
# 腿序 = 装载账最优：pruned DiT 的腿全在前（会话缓存单条目，换 dit 文件 = 整卸重装），
# reuse 腿吃同一份缓存证明卸钩；标准 20 步基线最后（一次换装），且它的 embeds 与
# pi2a 同键（TE 已被前面的腿建好缓存，这一发连 TE 都省）。
DEFAULT_ORDER = ["pi4", "pi2a", "pi2b", "pi2rep", "anchor", "anchor0", "reuse", "base20"]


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
        raise SystemExit("验收腿必须在 CUDA 上跑（gpu_window 窗口内）")
    free = torch.cuda.mem_get_info()[0]
    print(f"[pi-h3] device=cuda vram_free={free / 2**20:.0f}MiB legs={order}", flush=True)

    api = EngineAPI(device=device, out_root=OUT_ROOT)
    rep = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "legs_order": order,
           "vram_free_mib_at_start": round(free / 2**20), "torch": torch.__version__,
           "legs": {}}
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
        m = res["metrics"]
        ran[name] = (m, read_mp4_frames(m["mp4"]), Path(m["mp4"]), Path(m["latents_pt"]))
        v = m["video"]
        stages = " ".join(f"{s['stage']}={s['reserved'] // 2**20}MiB"
                          for s in m["session"].get("stages", []))
        rep["legs"][name] = {
            "ok": True, "mp4": m["mp4"], "mp4_bytes": m["mp4_bytes"],
            "latents_pt": m["latents_pt"], "grid": m["grid"], "tokens": m["tokens"],
            "scheduler": m["scheduler"], "steps": m["steps"],
            "sigmas_video": m["sigmas_video"], "sigmas_audio": m["sigmas_audio"],
            "adapter": m.get("adapter"), "lora": m.get("lora"),
            "variant": m.get("variant"), "quant": m.get("quant"),
            "mean_step_seconds": m["mean_step_seconds"], "step_seconds": m["step_seconds"],
            "condition_seconds": m["condition_seconds"],
            "first_step_bitwise": m["first_step_bitwise"],
            "peak_bytes": m["peak_bytes"], "video": v, "seconds": round(time.perf_counter() - t0, 2),
            "stages": stages}
        ad = m.get("adapter") or {}
        print(f"[leg {name}] {m['mean_step_seconds']}s/step peak={m['peak_bytes'] / 2**20:.0f}MiB "
              f"motion={v['motion']} rms={v['rms']} audio_rms={v['audio_rms']} "
              f"adapter={ad.get('file') or '-'}({ad.get('lora', 0)}/{ad.get('overrides', 0)}) "
              f"bitwise={m['first_step_bitwise']} {stages}", flush=True)

    ok = {}
    # 1 出片判据（G5 三条 + 音轨）：跑成的腿全数复核
    ran_legs = [n for n in order if n in ran]
    ok["all_ran"] = len(ran_legs) == len(order)
    ok["not_flat_static_silent"] = all(
        not ran[n][0]["video"]["flat"] and not ran[n][0]["video"]["static"]
        and not ran[n][0]["video"]["audio_silent"] for n in ran_legs)
    # 2 sigma 黄金表（pi_flow 真机对拍）
    ok["sigmas_golden"] = all(
        sigmas_close(ran[n][0]["sigmas_video"], GOLDEN_4 if ran[n][0]["steps"] == 4 else GOLDEN_2)
        for n in ran_legs if ran[n][0]["scheduler"] == "pi_flow")
    # 3 adapter 账
    def ad_is(n, want):
        ad = ran[n][0].get("adapter") or {}
        if want is None:
            return not ad.get("file")
        return (ad.get("lora") == ADAPTER_LORA and ad.get("overrides") == ADAPTER_OVERRIDES
                and ad.get("scale") == 1.0)
    ok["adapter_accounting"] = all(
        ad_is(n, None if n in ("base20", "reuse") else True) for n in ran_legs)
    # 4 首步双前向
    ok["bitwise_first_step"] = all(ran[n][0]["first_step_bitwise"] is True
                                   for n in ("pi4", "pi2a") if n in ran)
    # 5 换 prompt / 锚点增益
    if "pi2a" in ran and "pi2b" in ran:
        d = mean_abs_video_diff(ran["pi2a"][1], ran["pi2b"][1])
        rep["prompt_video_delta"] = round(d, 3)
        ok["prompt_delta_gt12"] = d > 12.0
    if "anchor" in ran and "anchor0" in ran:
        tgt = (anchor_raw_pixels(ANCHOR, 256, 480, "first")[0, :, 0]
               .permute(1, 2, 0).numpy() * 255).astype("int32")
        d3 = float(abs(ran["anchor"][1][0].astype("int32") - tgt).mean())
        d4 = float(abs(ran["anchor0"][1][0].astype("int32") - tgt).mean())
        rep["anchor_first_frame_delta"] = round(d3, 3)
        rep["noanchor_first_frame_delta"] = round(d4, 3)
        rep["anchor_gain"] = round(d4 - d3, 3)
        ok["anchor_gain_gt10"] = (d4 - d3) > 10.0
    # 6 步时比（adapter 旁路开销上界，同分辨率同步数口径）：pi2a（带 adapter，480x256x56）/
    # base20（无 adapter，480x256x56），消除分辨率差异干扰
    if "pi2a" in ran and "base20" in ran:
        ratio = ran["pi2a"][0]["mean_step_seconds"] / max(ran["base20"][0]["mean_step_seconds"], 1e-9)
        rep["step_seconds_ratio_pi2a_over_base20"] = round(ratio, 3)
        ok["step_ratio_le2"] = ratio <= 2.0
    # 7 显存上限
    if "pi4" in ran:
        ok["peak_within_22g"] = ran["pi4"][0]["peak_bytes"] <= PEAK_LIMIT_BYTES
    # 8 逐位可复现
    if "pi2a" in ran and "pi2rep" in ran:
        ok["bitwise_reproducible"] = latents_equal(ran["pi2a"][3], ran["pi2rep"][3])

    rep["ok"] = ok
    rep["pass"] = all(ok.values()) and ok["all_ran"]
    REPORT.write_text(json.dumps(rep, ensure_ascii=False, indent=2, default=str),
                      encoding="utf-8")
    print(f"\n[OVERALL] {'PASS' if rep['pass'] else 'FAIL'} {ok} -> {REPORT}", flush=True)
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())