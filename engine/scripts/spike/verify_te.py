"""M2b 取证：tokenizer 口径 + 50 层 conditioner 编码（两个 prompt 应明显不同）。"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch

from neolab.parts.h3.te import (attach_layer_streaming, encode_prompt, load_text_encoder,
                            load_tokenizer, te_meta)

t0 = time.time()
tok = load_tokenizer()
print("tokenizer:", type(tok).__name__, "vocab", tok.vocab_size)

prompt_a = "一只猫在草地上奔跑，阳光明媚"
prompt_b = "夜晚的城市街道，霓虹灯闪烁，镜头缓慢推进"
for p in (prompt_a, prompt_b):
    ids = tok(p, add_special_tokens=False)["input_ids"]
    print(f"tokens({len(ids)}):", ids[:12], "...", tok.decode(ids[:12]))

print("meta:", te_meta())
model, dtype = load_text_encoder()
print(f"[{time.time()-t0:.0f}s] TE loaded, dtype {dtype}")

attach_layer_streaming(model, device="cuda", buffer_device="cpu")
ea, ids_a = encode_prompt(model, tok, prompt_a)
print(f"[{time.time()-t0:.0f}s] encode A", tuple(ea.shape), "std", f"{ea.float().std().item():.3f}")
eb, _ = encode_prompt(model, tok, prompt_b)
print(f"[{time.time()-t0:.0f}s] encode B", tuple(eb.shape), "std", f"{eb.float().std().item():.3f}")

n = min(ea.shape[1], eb.shape[1])
cos = torch.nn.functional.cosine_similarity(
    ea[0, :n].float(), eb[0, :n].float(), dim=-1).mean().item()
print(f"mean cosine A~B over {n} aligned tokens: {cos:.3f}")
assert ea.shape[0] == 1 and ea.shape[2] == 5120
assert cos < 0.95, "两个 prompt 的 embedding 过于相似"
print(f"[{time.time()-t0:.0f}s] verify_te ok; peak VRAM "
      f"{torch.cuda.max_memory_allocated()/2**30:.1f} GiB")