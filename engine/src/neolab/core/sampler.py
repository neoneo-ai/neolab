"""家族中立的采样核（G4 门）：sigma 表与 kernel 由家族 spec 提供，循环/指标/取消由核心管。

`sample` 只认三件事：step_fn(x, sigma) -> 速度场、sigma 表、kernel 名（单流 = 图像）。
`sample_streams` 是它的多流版（M7 视频）：N 条流共用一次 step_fn、每流独立 sigma 表，
条件行（首尾帧锚点/参考）对核心透明——核心只按 sigma 表推进，不认行的语义。
各家族的 sigma 表（线性 shift / exp shift / 动态 mu / 双流平移）都在家族侧算，这里只消费结果。
"""
import math
import time

import numpy as np
import torch

from neolab.families.base import EngineError


def euler_step(x, v, sigma, sigma_next):
    """Euler 步（flow-match 口径）：x += (sigma_next - sigma) * v。

    逐位对齐 = diffusers `FlowMatchEulerDiscreteScheduler.step`：样本先升到 fp32、dt 在 fp32 里算、
    乘完再回模型 dtype。直接 bf16 相加与已验脚本差 1 ULP，累积到出图。
    """
    dt = (torch.tensor(float(sigma_next), dtype=torch.float32)
          - torch.tensor(float(sigma), dtype=torch.float32))
    return (x.to(torch.float32) + dt * v.to(torch.float32)).to(v.dtype)


# `er_sde` = ComfyUI `sample_er_sde`（`comfy/k_diffusion/sampling.py:1593`，VP ER-SDE-Solver-3，
# arXiv 2309.06169）。flow 模型（`ModelSamplingDiscreteFlow`，非 CONST）下 `sigma_to_half_log_snr(σ)
# = -log σ` -> `er_lambda = σ`、`alpha_t = 1`、`r_alpha = 1`，所以每步只吃 σ_s/σ_t 与噪声标度比。
# 它**有跨步状态**（上一步 x0 与其一阶差分），所以 kernel 是一族"工厂 -> 逐步函数"。
ER_SDE_INTEGRATION_POINTS = 200


def _er_sde_scaler(x):
    """ER-SDE 默认噪声标度 φ(x) = x · (exp(x**0.3) + 10)（上游同名默认实现）。"""
    return x * ((x ** 0.3).exp() + 10.0)


def make_euler_stepper(seed=None, **_):
    """`euler` 无状态：工厂直接交回纯函数（seed 只对随机 kernel 有意义）。"""
    return euler_step


def make_er_sde_stepper(seed=None, s_noise=1.0, max_stage=3, noise_scaler=None):
    """`er_sde` 逐步函数（有状态）：3 级 ER-SDE，逐行对齐上游 `sample_er_sde`。

    口径（与上游一致的细节，改一处就破逐位）：
      · `er_lambda_t = σ_t`（flow 分支），`dt = σ_t - σ_s`，`lambda_step_size = -dt / 200`，
        `lambda_pos = σ_t + i · step`（i = 0..199，fp32）；
      · 一级：`x = r·x + (1-r)·x0`，`r = φ(σ_t)/φ(σ_s)`；
      · 二级：`s = Σ 1/φ(pos) · step`，`x0_d = (x0 - x0_prev)/(σ_s - σ_prev)`，
        `x += (dt + s·φ(σ_t))·x0_d`；
      · 三级：`s_u = Σ (pos - σ_s)/φ(pos) · step`，`x0_u = (x0_d - x0_d_prev)/((σ_s - σ_prev2)/2)`，
        `x += (dt²/2 + s_u·φ(σ_t))·x0_u`；
      · 噪声项：`randn(x.shape, dtype=x.dtype, generator)` · `s_noise` · `sqrt(σ_t² - σ_s²·r²)`
        （负值 nan_to_num -> 0，这里用 `max(0, ·)` 等价处理）；
      · `σ_next == 0` 时直接落 `x0`（与上游同一条早停），**不加噪声**。
    seed 给了就逐位可复现：生成器口径同上游 `default_noise_sampler`
    （`torch.Generator(device=x.device)`，CPU 上 `seed + 1`）。
    """
    scaler = _er_sde_scaler if noise_scaler is None else noise_scaler
    state = {"i": 0, "old_x0": None, "old_x0_d": None, "old_sigma": None, "old_sigma2": None}
    gen = {"g": None}

    def _rng(x):
        if seed is None:
            return None
        if gen["g"] is None or gen["g"].device != x.device:
            g = torch.Generator(device=x.device)
            g.manual_seed(int(seed) + (1 if x.device.type == "cpu" else 0))
            gen["g"] = g
        return gen["g"]

    def step(x, v, sigma, sigma_next):
        x0 = x - float(sigma) * v
        if float(sigma_next) == 0:
            state["i"] += 1
            state["old_x0"], state["old_sigma"] = x0, torch.as_tensor(sigma, dtype=torch.float32,
                                                                     device=x.device)
            return x0
        lam_s = torch.as_tensor(sigma, dtype=torch.float32, device=x.device)
        lam_t = torch.as_tensor(sigma_next, dtype=torch.float32, device=x.device)
        stage_used = min(int(max_stage), state["i"] + 1)
        r = scaler(lam_t) / scaler(lam_s)
        x = r * x + (1 - r) * x0
        if stage_used >= 2:
            dt = lam_t - lam_s
            step_size = -dt / ER_SDE_INTEGRATION_POINTS
            lam_pos = lam_t + torch.arange(0, ER_SDE_INTEGRATION_POINTS, dtype=torch.float32,
                                           device=x.device) * step_size
            scaled = scaler(lam_pos)
            s = torch.sum(1 / scaled) * step_size
            x0_d = (x0 - state["old_x0"]) / (lam_s - state["old_sigma"])
            x = x + (dt + s * scaler(lam_t)) * x0_d
            if stage_used >= 3:
                s_u = torch.sum((lam_pos - lam_s) / scaled) * step_size
                x0_u = (x0_d - state["old_x0_d"]) / ((lam_s - state["old_sigma2"]) / 2)
                x = x + ((dt ** 2) / 2 + s_u * scaler(lam_t)) * x0_u
            state["old_x0_d"] = x0_d
        if s_noise > 0:
            noise = torch.randn(x.size(), dtype=x.dtype, layout=x.layout, device=x.device,
                                generator=_rng(x))
            var = lam_t ** 2 - lam_s ** 2 * r ** 2
            scale = var.sqrt().nan_to_num(nan=0.0)
            x = x + noise * float(s_noise) * scale
        state["i"] += 1
        state["old_sigma2"], state["old_sigma"], state["old_x0"] = state["old_sigma"], lam_s, x0
        return x

    return step


STEP_KERNELS = {"euler": make_euler_stepper, "er_sde": make_er_sde_stepper}



def simple_sigmas(steps, shift, table=1000):
    """ComfyUI `BasicScheduler('simple')` 同源 sigma 表：从 shift 后的 1000 步表均匀取值，末端补 0。

    逐位口径 = 已验脚本 `render_h3.comfy_simple_sigmas`（`tab[-(1 + int(x*ss))]` 的取整方向是逐位关键）。
    """
    if steps < 1:
        raise EngineError("steps_invalid", f"steps={steps} 必须 >= 1")
    u = torch.arange(1, table + 1, dtype=torch.float64) / table
    tab = shift * u / (1.0 + (shift - 1.0) * u)
    ss = table / steps
    out = [float(tab[-(1 + int(x * ss))]) for x in range(steps)]
    out.append(0.0)
    return out


def pi_flow_sigmas(steps, shift, max_raw_t=1.0, final_scale=0.5):
    """pi-Flow v2 少步 sigma 表（蒸馏 adapter 口径，2/4 步档）：raw 均匀格 + 末步收缩 + shift + 补 0。

    逐位口径 = LakonLab `FlowEulerODEScheduler.set_timesteps`（Apache-2.0）：
      endpoint = (max_raw_t - 0)·final_scale / (steps - 1 + final_scale)      （min_raw_t = 0）
      raw = linspace(max_raw_t, endpoint, steps)（float64）
      σ' = s·σ/(1+(s-1)σ)（与 simple_sigmas 表值同一变换），末端补 0。
    与 simple 表的差别：simple 在 shift 域均匀取 1000 步表，这里在 raw 域均匀且末步按
    final_scale 收缩——少步蒸馏轨迹按这张格校准。步数合法性（adapter 只验过的档）由
    家族侧执法，这里只管表形。音频流沿用核心既有链：对视频表做 `time_shift_sigma`
    平移 = 对同一条 raw 格单独 shift（数学恒等，黄金值测试执法）。
    """
    if steps < 1:
        raise EngineError("steps_invalid", f"steps={steps} 必须 >= 1")
    n = int(steps)
    endpoint = max_raw_t * final_scale / (n - 1 + final_scale)
    raw = torch.linspace(max_raw_t, endpoint, n, dtype=torch.float64).tolist()
    out = [float(shift * r / (1.0 + (shift - 1.0) * r)) for r in raw]
    out.append(0.0)
    return out


def _betacf(a, b, x):
    """不完全 beta 函数的连分数（Lentz 算法，Numerical Recipes 口径）。"""
    max_iter, eps, tiny = 300, 3e-16, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a, b, x):
    """正规化不完全 beta 函数 I_x(a, b)（= Beta 分布 CDF），精度 ~1e-15。"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    if x < (a + 1.0) / (a + b + 2.0):
        front = math.exp(lbeta + a * math.log(x) + b * math.log1p(-x))
        return front * _betacf(a, b, x) / a
    front = math.exp(lbeta + b * math.log1p(-x) + a * math.log(x))
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def beta_ppf(p, a, b, tol=1e-14, max_iter=200):
    """Beta(a, b) 分布 CDF 的逆（scipy.stats.beta.ppf 口径，零 scipy 依赖）。

    二分法（CDF 单调）；对称 a==b 的 p==0.5 是精确点——scipy 给 0.5±1ulp，
    rint(·×999) 落点 499.5 在银行家舍入与 +1ulp 两种口径下都得 500，精确值
    让两边一致（金标测试执法；其余契约点距 .5 边界 ≥0.004，二分精度绰绰有余）。
    """
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    if a == b and p == 0.5:
        return 0.5
    lo, hi = 0.0, 1.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if _betainc(a, b, mid) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def beta_sigmas(steps, shift, alpha=0.6, beta=0.6, table=1000):
    """ComfyUI `beta_scheduler` 同源 sigma 表（stage-dmd 补丁 8 步契约；arXiv 2407.12173 口径）。

    逐位口径 = comfy/samplers.py:beta_scheduler：
      ts   = 1 - linspace(0, 1, steps, endpoint=False)   （numpy float64，与上游同构造逐位）
      idx  = rint(beta.ppf(ts, α, β) · (table-1))        （ppf = 纯实现，金标测试钉 scipy 值）
      sigs = dedup(tab[idx]) + [0]                       （tab = 与 simple_sigmas 同一张 shift 后 1000 步表）
    与 simple 的差别：均匀格 → Beta(0.6,0.6) ppf 格（对称 U 形，两端密中间疏）。
    音频表沿用核心 time_shift_sigma 链（video.py 分派自动）。
    """
    if steps < 1:
        raise EngineError("steps_invalid", f"steps={steps} 必须 >= 1")
    u = torch.arange(1, table + 1, dtype=torch.float64) / table
    tab = shift * u / (1.0 + (shift - 1.0) * u)
    total = table - 1
    ts_p = 1 - np.linspace(0.0, 1.0, int(steps), endpoint=False)
    idx = [int(round(beta_ppf(float(p), alpha, beta) * total)) for p in ts_p]
    sigs, last = [], -1.0
    for t in idx:
        if t != last:
            sigs.append(float(tab[t]))
        last = t
    sigs.append(0.0)
    return sigs


def time_shift_sigma(sigma, from_shift, to_shift):
    """ComfyUI 同款 sigma 平移：σ' = s2·b/(1+(s2-1)b)，b 为 s1 域的反演底。

    视频/音频双流各有一条 shift（出厂值由家族 `video_sampling` 声明），音频表由视频表平移得到，
    这样两条流在同一批步序号上推进（`sample_streams` 要求步数一致）。
    """
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


def _stream_stats(x, v):
    """每步三条标量（均值 / 潜变量 rms / 速度场 rms）——**留在设备上，不落 CPU**。

    M21 口径：既往每步 `float(...)` 三次 = 每发 `nsteps × 3` 次 GPU→CPU 同步（9 步 27 次，
    每次都在等前面排队的 kernel 跑完），采样期的墙钟里这是纯开销。改成设备侧累积、
    收尾一次搬回（`_stats_flush`）：**数值逐位不变** —— 标量张量本身一个没动，
    `.cpu()` 后 `float()` 的换算路径与既往 `.item()` 同一条（fp32 -> Python float）。
    """
    f = x.detach().float()
    return [f.mean(), f.square().mean().sqrt(), v.detach().float().square().mean().sqrt()]


def _stats_flush(traj):
    """把轨迹标量一次性搬回 CPU（全程一次同步），换算成 metrics 的圆整值（6 位）。

    形状口径与既往一致：`traj[步][流][3]`，逐格 `round(float(v), 6)`。
    """
    if not traj:
        return []
    vals = torch.stack([s for row in traj for cell in row for s in cell]).cpu()
    out, k = [], 0
    for row in traj:
        cells = []
        for _ in row:
            cells.append([round(float(vals[k + m]), 6) for m in range(3)])
            k += 3
        out.append(cells)
    return out




def sample_streams(step_fn, xs, sigmas_list, kernel, progress=None, check_determinism=False,
                   device=None, cancel=None, trace=None, seed=None, step_cache_threshold=None,
                   step_hook=None):
    """多流串行采样：`step_fn(step, sigmas_this_step, xs) -> [v...]`（与 `xs` 同序同形）。

    `xs` 是推进中的**当前**流值（step_fn 不得就地改它）。返回 {x, trajectory, step_seconds,
    mean_step_seconds, first_step_bitwise, peak_bytes}。每条流的 `sigmas` 末端是 0（最后一步直接落
    x0）；所有流的步数必须一致（同一批步序号联合前向）。
    `first_step_bitwise` = 首步速度场逐位同（联合前向的自洽判据，M6 同款）。
    `seed` 只对随机 kernel（`er_sde`）有意义：写进每条流各自的生成器（第 j 条流用 `seed + j`），
    同一 seed 逐位可复现；`euler` 忽略它。kernel 是"工厂 -> 逐步函数"，状态（er_sde 的上一步 x0）
    按流独立，不跨流共享。
    `step_cache_threshold`（TeaCache 步间缓存，家族中立）：None 或 <=0 = 关（数值路径逐位同既往）；
    >0 = 开。判据 = 相邻步潜变量的相对 L1 距离（输入侧、前向前可算、零额外前向）逐步累积，
    累积值 < 阈值则**跳步**：不调 step_fn、复用上一已算速度场推进 Euler（dt 仍取本步 sigma 差）。
    首步（i=0）与末步（i=nsteps-1，落 x0）恒算；累积过阈即强制重算并清零。返回 dict 带
    `cache_skipped` / `cache_threshold` 落账（跳了几步是省时的证据，不藏状态）。
    `step_hook(i, step_seconds)` 每步计时后回调一次（溢页看门狗等逐步监测；默认 None =
    零行为变化）。hook 抛的异常（如 `vram_spill`）原样穿透采样循环 = 显式失败。
    """
    if kernel not in STEP_KERNELS:
        raise EngineError("kernel_unsupported",
                          f"kernel {kernel!r} 未实现；已实现：{sorted(STEP_KERNELS)}")
    n = len(xs)
    if n < 1:
        raise EngineError("streams_empty", "至少一条流")
    if len(sigmas_list) != n:
        raise EngineError("streams_mismatch",
                          f"{n} 条流要 {n} 张 sigma 表，收到 {len(sigmas_list)} 张")
    nsteps = len(sigmas_list[0]) - 1
    if nsteps < 1:
        raise EngineError("sigmas_empty", "sigma 表至少 2 项（末端补 0）")
    for i, sigmas in enumerate(sigmas_list):
        if len(sigmas) - 1 != nsteps:
            raise EngineError("streams_steps_mismatch",
                              f"流 {i} 的步数 {len(sigmas) - 1} 与流 0 的 {nsteps} 不一致")
    factory = STEP_KERNELS[kernel]
    kerns = [factory(seed=None if seed is None else int(seed) + j) for j in range(n)]
    xs = [x.clone() for x in xs]
    traj, per_step = [], []
    deterministic = None
    # TeaCache 步间缓存：threshold=None/<=0 = 关（下面 cache_on=False，循环体逐位同既往）。
    # 状态全在 CPU 侧分支，张量克隆只在 cache_on 时发生 —— 关着时零额外显存、零额外同步。
    cache_on = step_cache_threshold is not None and float(step_cache_threshold) > 0
    cache_prev_xs, cache_last_vs, cache_accum, cache_skipped = None, None, 0.0, 0
    # 推理模式由核心兜底：家族 predict 若漏了 no_grad，autograd 图会逐步累积爆显存
    with torch.no_grad():
        for i in range(nsteps):
            t0 = time.perf_counter()
            sig = [float(s[i]) for s in sigmas_list]
            skip = False
            if cache_on and 0 < i < nsteps - 1 and cache_last_vs is not None:
                resid = 0.0
                for j in range(n):
                    prev = cache_prev_xs[j]
                    resid = max(resid, float((xs[j] - prev).abs().sum())
                                / (float(prev.abs().sum()) + 1e-12))
                cache_accum += resid
                if cache_accum < step_cache_threshold:
                    skip = True
                    cache_skipped += 1
            if skip:
                vs = cache_last_vs
            else:
                vs = step_fn(i, sig, xs)
                if len(vs) != n:
                    raise EngineError("streams_mismatch",
                                      f"step_fn 第 {i + 1} 步返回 {len(vs)} 条速度场，要 {n} 条")
                if check_determinism and i == 0:
                    vs2 = step_fn(i, sig, xs)
                    deterministic = all(bool(torch.equal(a, b)) for a, b in zip(vs, vs2))
                if cache_on:
                    cache_last_vs = [v.detach().clone() for v in vs]
                    cache_accum = 0.0
            if cache_on:
                cache_prev_xs = [x.detach().clone() for x in xs]
            for j, x in enumerate(xs):
                xs[j] = kerns[j](x, vs[j], sigmas_list[j][i], sigmas_list[j][i + 1])
            if device is not None and torch.cuda.is_available():
                torch.cuda.synchronize(device)  # 每步计时要等 GPU，否则 s/step 是排队假数
            dt = time.perf_counter() - t0
            per_step.append(dt)
            traj.append([_stream_stats(xs[j], vs[j]) for j in range(n)])
            if progress is not None:
                # 第四位 = 本步墙钟：一步完成即给出（监控页的逐步账吃这一拍）
                progress("denoise", i + 1, nsteps, dt)
            if trace is not None and device is not None and torch.cuda.is_available():
                trace(i, torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device))
            if cancel is not None and cancel():
                raise EngineError("job_cancelled", f"第 {i + 1} 步被取消")
            if step_hook is not None:
                step_hook(i, dt)
    peak = torch.cuda.max_memory_allocated(device) if (device and torch.cuda.is_available()) else 0
    return {"x": xs, "trajectory": _stats_flush(traj),
            "step_seconds": [round(s, 3) for s in per_step],
            "mean_step_seconds": round(sum(per_step) / len(per_step), 3) if per_step else 0.0,
            "first_step_bitwise": deterministic, "peak_bytes": int(peak),
            "cache_skipped": cache_skipped, "cache_threshold": step_cache_threshold}



def sample(step_fn, x, sigmas, kernel, progress=None, check_determinism=False,
           device=None, cancel=None, trace=None, seed=None, step_cache_threshold=None,
           step_hook=None):
    """串行采样循环，返回 {x, trajectory, step_seconds, mean_step_seconds,
    first_step_bitwise, peak_bytes}。`sigmas` 末端是 0（最后一步直接落 x0）。

    `trace(i, allocated, reserved)` 每步回调显存读数（大尺寸跑的显存账，24G 卡要这个证据）。
    `seed` 只喂随机 kernel（er_sde）；单流 = `sample_streams` 的 N=1 特例（图像家族走这条，
    出图口径逐位不变）。`step_cache_threshold` 同 `sample_streams`（None/<=0 = 关，逐位同既往）。
    `step_hook` 同 `sample_streams`（默认 None = 零行为变化）。
    """
    res = sample_streams(lambda i, sig, xs: [step_fn(xs[0], sig[0])], [x], [sigmas], kernel,
                         progress=progress, check_determinism=check_determinism,
                         device=device, cancel=cancel, trace=trace, seed=seed,
                         step_cache_threshold=step_cache_threshold, step_hook=step_hook)
    res["x"] = res["x"][0]
    res["trajectory"] = [row[0] for row in res["trajectory"]]
    return res
