"""M10 第三刀探针：MOSS LoRA 注入的落点账、生命周期与出图影响（本机真件，不要 GPU）。

三段（`python scripts/spike/m10_lora_probe.py <plan|inject|sample>`，默认 `all`）：
  · `plan`   —— header-only：本机 7 发 LoRA 的键表/段展开/宽度对账/alpha 账（不载权重）；
  · `inject` —— 真件 int8 DiT（量化基座）+ 拆开形 1 发 + 融合形 1 发：注入统计、
                前向有限且随 LoRA 变、卸钩后**逐位**回基座（会话复用不残留）；
  · `sample` —— er_sde 10 步出图：带 LoRA vs 不带 LoRA 的图差异 + 同 seed 逐位复现。

段序口径（写在这里是为了让探针自己说清它在验什么）：拆开形 `proj.{q,k,v}` 落进融合
`proj.qkv` 的行切片 = 源端 `comfy/lora.py:359-369` 的 MOSSImage 映射
`(proj.qkv, (0, i*third, third))`；数学判据在 `tests/test_moss_lora.py`（含
"拆开形参数化 vs 融合形行切" 的同权重逐位同前向），这里只验真件链路不塌。
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "spike"))

import m10_probe_families as probe  # 靶子清单的单一来源（与家族探针同一条口径）

import neolab.engine.families  # noqa: F401  import 即注册
from neolab.engine import registry
from neolab.engine.families import moss as moss_family
from neolab.parts.moss import lora as mlora

LORA_DIR = probe.ROOT / "loras" / "MOSS"
DIT = probe.ROOT / probe.MOSS_DIT_SFT
VAE = probe.ROOT / "vae" / "flux2-vae_small.safetensors"
SPLIT_LORA = "Moss-RealismEnhancer-V1.safetensors"        # 拆开形 q/k/v（41 层 × 6 目标）
FUSED_LORA = "moss_pussy_lora_v3.0_face.safetensors"     # 融合形 qkv/o/ffn_up_gate/ffn_down


def plan():
    """7 发真 LoRA 的注入侧展开账：条数、段切片数、宽度对账、alpha 账、基模落点在场数。"""
    print("### LoRA 注入 · plan（header-only，不载权重）")
    print(f"    inject_ready={mlora.LORA_INJECT_READY} seg_order={mlora.FUSED_SEGMENT_ORDER}")
    print(f"    slice_evidence={mlora.MOSS_LORA_SLICE_EVIDENCE}")
    print(f"    reject_targets={list(mlora.MOSS_LORA_REJECT_TARGETS)} "
          f"strength_limit={mlora.STRENGTH_LIMIT}")
    if not LORA_DIR.is_dir():
        print(f"    本机无此件（{LORA_DIR}）")
        return
    dit_header = registry.header_shapes(DIT) if DIT.is_file() else None
    for p in sorted(LORA_DIR.rglob("*.safetensors")):
        rep = mlora.read_moss_lora_header(p, dit_header=dit_header)
        entries = mlora.load_moss_loras([{"path": str(p), "strength": 1.0}])
        seg = sum(1 for e in entries if e["fused"] == "proj.qkv")
        widths = all(int(e["B"].shape[0]) == probe_keymap_widths(e)[0]
                     and int(e["A"].shape[1]) == probe_keymap_widths(e)[1] for e in entries)
        print(f"    {p.name}: sig={rep['signature']} pairs={rep['pairs']} mapped={rep['mapped']} "
              f"ranks={dict(rep['ranks'])} forms={dict(rep['forms'])} alpha={rep['alpha_keys']} "
              f"layers={rep['layers']} entries={len(entries)} segmented={seg} "
              f"width_ok={widths} width_mismatch={rep['width_mismatch']} "
              f"dit_targets_present={rep.get('dit_targets_present')}")


def probe_keymap_widths(entry):
    from neolab.parts.moss import keymap

    return keymap.MOSS_WIDTHS[entry["target"]]


def _assets():
    if not DIT.is_file():
        print(f"    本机无此件（{DIT}）")
        return None
    t0 = time.perf_counter()
    assets = moss_family.load_assets({"dit": DIT}, device="cpu", dtype=torch.bfloat16,
                                     roles=("dit",))
    return assets, time.perf_counter() - t0


def inject():
    """真件注入账：量化基座全走旁路（baked=0），卸钩后前向**逐位**回基座。"""
    print("### LoRA 注入 · 真件 int8 DiT（前向旁路 + 卸钩还原）")
    got = _assets()
    if got is None:
        return
    assets, load_s = got
    text_dim = int(assets["stats"]["dit"]["text_dim"])
    torch.manual_seed(5)
    x = torch.randn(1, 32, 8, 8, dtype=torch.bfloat16)
    ctx = torch.randn(1, 16, text_dim, dtype=torch.bfloat16)
    req = SimpleNamespace(cfg=1.0, lora=[])

    def fwd():
        return moss_family.predict(assets, x, 0.5, {"context": ctx}, req, "cpu", torch.bfloat16)

    base = fwd()
    loras = [{"path": str(LORA_DIR / SPLIT_LORA), "strength": 0.8},
             {"path": str(LORA_DIR / FUSED_LORA), "strength": 1.0}]
    t0 = time.perf_counter()
    state = moss_family.apply_loras(assets, SimpleNamespace(lora=loras), "cpu", torch.bfloat16)
    apply_s = time.perf_counter() - t0
    out = fwd()
    st = state["stats"]
    moss_family.release_loras(assets, state, "cpu", torch.bfloat16)
    back = fwd()
    print(f"    load_s={load_s:.1f} quantized={assets['stats']['dit']['quantized']} "
          f"text_dim={text_dim} apply_s={apply_s:.1f}")
    print(f"    targets={st['targets']} bypass={st['bypass']} baked={st['baked']} "
          f"segmented={st['segmented']} unmapped={len(st['unmapped'])} sources={st['sources']}")
    print(f"    finite={bool(torch.isfinite(out).all())} "
          f"maxdiff_vs_base={float((out - base).abs().max()):.5f} mean={float(out.mean()):.5f} "
          f"restore_bitwise={bool(torch.equal(back, base))} "
          f"hooks_left={sum(len(m._forward_hooks) for m, _ in state['hooks'])}")


def sample(steps=10, size=64):
    """出图影响：同 seed 同潜变量，LoRA 开/关的图差 + 无 LoRA 复跑逐位复现（链路不塌）。"""
    print("### LoRA 注入 · 出图影响（er_sde 10 步，零条件）")
    from neolab.engine.image import image_stats, to_uint8
    from neolab.engine.sampler import sample as run_sample
    from neolab.engine.schema import GenerateRequest

    if not VAE.is_file() or not (LORA_DIR / SPLIT_LORA).is_file():
        print(f"    缺件（vae={VAE.is_file()} lora={(LORA_DIR / SPLIT_LORA).is_file()}）")
        return
    if not DIT.is_file():
        print(f"    本机无此件（{DIT}）")
        return
    t0 = time.perf_counter()
    assets = moss_family.load_assets({"dit": DIT, "vae": VAE}, device="cpu",
                                     dtype=torch.bfloat16, roles=("dit", "vae"))
    print(f"    load_s={time.perf_counter() - t0:.1f}")
    req = GenerateRequest(prompt="", family="moss", width=size, height=size, seed=7,
                          steps=steps, sampler="er_sde", cfg=1.0,
                          lora=[{"path": str(LORA_DIR / SPLIT_LORA), "strength": 0.8}])
    cond = {"context": torch.zeros(1, 16, assets["stats"]["dit"]["text_dim"],
                                   dtype=torch.bfloat16)}
    sigmas = moss_family.SAMPLING.sigmas(steps, moss_family.MOSS.latent.tokens(size, size),
                                         moss_family.SAMPLING.shift)

    def run():
        x = moss_family.prepare_latent(assets, req, cond, "cpu", torch.bfloat16)
        return run_sample(lambda xx, s: moss_family.predict(assets, xx, s, cond, req, "cpu",
                                                             torch.bfloat16),
                          x, sigmas, "er_sde", seed=req.seed)

    t0 = time.perf_counter()
    state = moss_family.apply_loras(assets, req, "cpu", torch.bfloat16)
    try:
        res_l = run()
        img_l = moss_family.decode(assets, res_l["x"], req, "cpu", torch.bfloat16)
    finally:
        moss_family.release_loras(assets, state, "cpu", torch.bfloat16)
    sample_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    res_b = run()
    img_b = moss_family.decode(assets, res_b["x"], req, "cpu", torch.bfloat16)
    res_b2 = run()
    no_lora_s = time.perf_counter() - t0
    st_l, st_b = image_stats(img_l), image_stats(img_b)
    png = ROOT / "reports" / "spike" / "m10_lora_image.png"
    if png.parent.is_dir():
        from PIL import Image

        Image.fromarray(to_uint8(img_l), mode="RGB").save(png)
    print(f"    lora: targets={state['stats']['targets']} bypass={state['stats']['bypass']} "
          f"segmented={state['stats']['segmented']} sample_s={sample_s:.1f} "
          f"no_lora_s={no_lora_s:.1f}")
    print(f"    with_lora rms={st_l['rms']:.4f} flat={st_l['flat']} nan={st_l['nan']} "
          f"inf={st_l['inf']} ch0={st_l['channel_stats'][0]}")
    print(f"    base    rms={st_b['rms']:.4f} flat={st_b['flat']} nan={st_b['nan']} "
          f"inf={st_b['inf']} ch0={st_b['channel_stats'][0]}")
    print(f"    image_maxdiff={float((img_l - img_b).abs().max()):.4f} "
          f"latent_maxdiff={float((res_l['x'] - res_b['x']).abs().max()):.5f} "
          f"seed_repro_bitwise={bool(torch.equal(res_b['x'], res_b2['x']))} png={png}")


if __name__ == "__main__":
    sub = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in (("plan", plan), ("inject", inject), ("sample", sample)):
        if sub in (name, "all"):
            fn()

