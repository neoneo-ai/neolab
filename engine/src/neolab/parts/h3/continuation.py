"""continuation 前缀钉扎 hook（plan §10.4 Phase 2 item 3；FreeVideo Prefix pre-hook 同构）。

装法：模型级 `register_forward_pre_hook(hook, with_kwargs=True)` —— 跑在任何块级 hook 之前
（H3QtStreaming 的块级 hook 只搬权重、不碰行输入），采样器与其 RNG 零改动。状态住
`model.__dict__[CONTINUATION_ATTR]`（DWD 捕获同模式）：每发 `prepare_streams` 置 payload
或失活；失活时 hook 纯放行（会话复用零残留，非 continuation 路逐位不变）。

每步 before()（FreeVideo :604-693 同构，适配 neolab 行表契约）：
  ① clone hidden/audio 行表，覆写 overlap 视频行为存尾前缀行（patchify 2-D 行表，
     目标视频行连续头部）——clone 永不写回流存储（采样器的 xs 不得被 hook 污染；
     最终写回是解码侧 finish 的职责）；
  ② overlap 音频行按声道写回 clean 行（channel-major [2, T, 32]：两声道的 overlap
     ticks **不连续**，逐声道写；D6：v1 只 clean，renoise 独立 RNG knob 留 Phase 4）；
  ③ overlap 行的 timestep 钉 CLEAN_T=1.0（H3 clean-at-1 约定），(timestep,
     timestep_indices) 用 unique+inverse 重建——与官方 `build_row_timesteps` 同口径
     （模型侧 `adaln_indices` 与 `norm_out` 都出自这一对，AdaLN 调制时钟正确性）。

纯逻辑、Tier A 可单测（无 GPU、无真模型）：hook 是 (state, args, kwargs) 的纯函数。
"""
import torch

# hook 状态在 model.__dict__ 的键（公开常量名，R4；值带下划线 = 模型内部键）
CONTINUATION_ATTR = "neolab_continuation"
CLEAN_T = 1.0          # H3 干净端约定（音频条件行同值；视频 overlap 行也钉这里）


def attach_continuation_hook(model):
    """幂等：首次调用注册 pre-hook 并返回状态 dict；后续调用原样返回既有状态。"""
    state = model.__dict__.get(CONTINUATION_ATTR)
    if state is not None:
        return state
    state = {"active": False, "payload": None}
    model.__dict__[CONTINUATION_ATTR] = state
    model.register_forward_pre_hook(_pre, with_kwargs=True)
    return state


def _pre(mod, args, kwargs):
    state = mod.__dict__.get(CONTINUATION_ATTR)
    if state is None or not state["active"]:
        return None
    p = state["payload"]
    n_v, n_a = int(p["n_cond_v"]), int(p["n_cond_a"])
    n_ov = int(p["overlap_rows"])
    ticks, num_audio = int(p["audio_ticks"]), int(p["num_audio"])
    hidden = kwargs["hidden_states"].clone()
    audio = kwargs["audio_hidden_states"].clone()
    hidden[:, n_v:n_v + n_ov] = p["video_rows"].to(hidden.dtype)
    ar = p["audio_rows"].to(audio.dtype)              # (2, ticks, 32)
    audio[:, n_a:n_a + ticks] = ar[0]
    audio[:, n_a + num_audio:n_a + num_audio + ticks] = ar[1]
    # 时钟重建：逐行 timestep 从 (timestep, timestep_indices) 展开，overlap 行的 packed
    # 位置钉 CLEAN_T，再 unique+inverse（与 build_row_timesteps 同口径）
    ts, idx = kwargs["timestep"], kwargs["timestep_indices"]
    row_t = ts.index_select(0, idx)
    row_t[p["video_packed"]] = CLEAN_T
    row_t[p["audio_packed"]] = CLEAN_T
    new_ts, new_idx = torch.unique(row_t, sorted=True, return_inverse=True)
    out = dict(kwargs)
    out["hidden_states"] = hidden
    out["audio_hidden_states"] = audio
    out["timestep"] = new_ts
    out["timestep_indices"] = new_idx.reshape(idx.shape)
    return (args, out)