r"""扫描模型根生成模型路径索引（只存路径，不复制大文件）。

缺省根与 `core/registry.py:resolve_model_root` 同一派生口径（marker 上溯仓库根 ->
`<仓库根>/models`）；quant 层不 import core（R3），推导逻辑在此自行落地一份。
调用方（registry / CLI）传 root 覆盖，缺省只是独立跑 `python -m neolab.quant.model_index` 时用。
"""
import json
import re
import sys
from pathlib import Path


def _default_root() -> Path:
    """marker 上溯仓库根（含 `.git` 的祖先）-> `<仓库根>/models`；找不到 = 回落 CWD。"""
    p = Path(__file__).resolve()
    for cand in (p, *p.parents):
        if (cand / ".git").exists():
            return cand / "models"
    return Path.cwd() / "models"


MODELS_ROOT = _default_root()  # 模型根缺省（可移植派生），索引唯一来源
FORMAT_IN_NAME = re.compile(
    r"(int8_convrot|int4_convrot|int8_tensorwise|convrot_w4a4|fp8_scaled|nvfp4_awq|nvfp4|w4a8|w6a8|w4a16|int8|fp8|fp16|bf16|fp32)")


def classify(topdir: str, name: str) -> str:
    """角色由**目录**定，扩展名只定容器：`.gguf` 是容器格式，不是角色。

    真机 `diffusion_models/QwenImage2.1/qwen-image-2.1-Q8_0.gguf` 是 DiT（ComfyUI-GGUF
    的扩散导出，297 张量与 q21 模板逐形状全等）—— 按扩展名判成 llm 会让 Studio 与引擎
    一起认错角色。只有目录本身是 llm 时才按 gguf 记。
    """
    low = name.lower()
    if topdir == "text_encoders":
        return "te"
    if topdir == "vae":
        return "audio_vae" if "audio" in low else "vae"
    if topdir == "vae_approx":
        return "tae"
    if topdir == "loras":
        return "lora"
    if topdir == "controlnets":
        return "controlnet"
    if topdir in ("latent_upscale_models", "upscale_models"):
        return "upscaler"
    if topdir == "diffusion_models":
        return "dit"
    if low.endswith(".gguf"):
        return "gguf"
    return topdir


def scan(root: Path = MODELS_ROOT, min_size_mb: int = 50):
    entries = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in (".safetensors", ".gguf", ".pt", ".pth", ".bin"):
            continue
        size = path.stat().st_size
        if size < min_size_mb * 1024 * 1024:
            continue
        topdir = path.relative_to(root).parts[0]
        match = FORMAT_IN_NAME.search(path.name.lower())
        entries.append({
            "path": str(path),
            "family": classify(topdir, path.name),
            "format_hint": match.group(0) if match else "plain",
            "size_gb": round(size / 1024**3, 2),
        })
    entries.sort(key=lambda e: (e["family"], -e["size_gb"]))
    return entries


def main(argv):
    out = Path(__file__).resolve().parents[3] / "reports" / "model_index.json"
    entries = scan()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = {}
    for e in entries:
        counts.setdefault(e["family"], [0, 0.0])
        counts[e["family"]][0] += 1
        counts[e["family"]][1] += e["size_gb"]
    for family, (n, gb) in sorted(counts.items()):
        print(f"{family:14s} {n:4d}  {gb:8.1f} GB")
    print(f"total {len(entries)} files -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
