"""第三方引擎 provider A/B 台架驱动（tela CLI / tela serve / ComfyUI 临时实例三条腿）。

与 scripts/perf/h3_video_bench.py（引擎腿）、scripts/perf/comfyui_h3_baseline.py（ComfyUI 腿）
同口径配对：canonical 场景 = 1212c prompt、864x480、73 帧、20 步、euler、cfg 1.0、fps 24、
int8、seed = 0/1/2（第 i 轮 seed = i，与引擎/ComfyUI 两脚本的 seed+i-1 逐位对齐）。

子命令（gpu_window 一个窗口里按序各跑一次，恢复只在全部腿后做一次）：
  tela-cli    tela render 一次性 x3；产物/日志/JSON 账落 reports/tela/raw/
  tela-serve  tela serve 常驻：/readyz 就绪 -> /v1/videos x3 -> /content 取件 -> /free -> 收进程
  comfyui     拉临时 ComfyUI 实例（默认 8195，避开 8188/8191 隔离红线）
              -> comfyui_h3_baseline.py --rounds=3 -> 收进程树

口径纪律（都是调研实测钉下来的，别改回去）：
  · 模型资产一律绝对路径：tela 裸名解析平面一层不递归（native/src/core/parse.h resolve_model），
    DiT/LoRA 在 F:\\models 的家族子目录里，裸名必落空；TE/VAE 平面可解析，但也走绝对路径求稳。
  · TE 显式钉 int8_convrot：tela --text-encoder 缺省在 Blackwell 上 auto 先挑 nvfp4_awq、再 int4，
    与引擎出厂档（int8 convrot）不同件 —— 不钉死就不是同件 A/B。
  · --spark off 显式写（--checkpoint 给了缺省即 off，写出来是给日志留证）= dense，对引擎 flex。
  · --shift 12/3 = tela 缺省（video 12 / audio 3），与引擎 H3 出厂 shift_video=12.0 同格。
  · --models <模型根>：VAE 按名解析要靠它（视频 VAE int8 convrot / 音频 VAE fp32 都在模型根 vae/ 平面）。
  · ffmpeg/ffprobe：tela 硬依赖 PATH 裸名调起；%LOCALAPPDATA%\\ffmpeg 在场就注入本进程 PATH。
  · TELA_CACHE/TELA_SPILL_DIR 缺省挪到模型根同盘（C: 紧）；COMFYUI_MODELS=off（只认绝对路径与 --models）。
  · H3_HOST_RAM_MB = 腿开跑时实测可用内存：tela 规划器按真实头寸算流式/spill，
    不吃「物理 RAM 93.6G、实际可用 14G」的虚账（Strata 常驻时尤其要钉）。
  · 不静默降级：资产缺件 = 本腿显式拒跑（rc=2 + 缺什么说什么）；serve/实例起不来 = 腿失败记账，
    不拿半截数据当结果。
"""
import argparse
import ctypes
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENV_PY = ROOT.parent / ".venv" / "Scripts" / "python.exe"
PROMPT = ("A red paper boat drifting down a rain-soaked city street at night, "
          "neon reflections, cinematic slow motion (rerun 1212c)")
SIZE = "864x480"
WIDTH, HEIGHT, FRAMES, STEPS = 864, 480, 73, 20
SEEDS = (0, 1, 2)
SHIFT = "12/3"
TELE_RE = re.compile(r"\[tela:perf\]|peak|vram|wall|second|\bdit\b|decode|load", re.IGNORECASE)


def say(msg):
    print(f"[provider_ab] {msg}", flush=True)


def stamp_now():
    return datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def avail_ram_gb():
    class Stat(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    st = Stat()
    st.dwLength = ctypes.sizeof(Stat)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return None
    return round(st.ullAvailPhys / 2**30, 2)


def port_free(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def pick_port(base, tries=10):
    for offset in range(tries):
        if port_free(base + offset):
            return base + offset
    return 0


def http_json(url, payload=None, timeout=60):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            return resp.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as exc:
        return exc.code, {"error": exc.read().decode("utf-8", "replace")[:500]}


def tail_lines(path, limit=40):
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-limit:]
    except OSError:
        return []


def telemetry_lines(path, limit=120):
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return [ln.strip()[:400] for ln in lines if TELE_RE.search(ln)][-limit:]


def common_env(args):
    env = dict(os.environ)
    ffmpeg_dir = Path(os.environ.get("LOCALAPPDATA", "")) / "ffmpeg"
    if (ffmpeg_dir / "ffmpeg.exe").exists():
        env["PATH"] = str(ffmpeg_dir) + os.pathsep + env.get("PATH", "")
    env["COMFYUI_MODELS"] = "off"
    env["NO_COLOR"] = "1"
    if args.cache_dir:
        cache_dir = Path(args.cache_dir)
    else:
        drive = os.path.splitdrive(args.models_root)[0]
        base = Path(drive + os.sep) if drive else Path(os.environ.get("LOCALAPPDATA", ""))
        cache_dir = base / "tela_cache"
    env["TELA_CACHE"] = str(cache_dir)
    env.setdefault("TELA_SPILL_DIR", str(cache_dir / "spill"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    ram = avail_ram_gb()
    if ram is not None:
        env["H3_HOST_RAM_MB"] = str(int(ram * 1024))
    return env, ram, str(cache_dir)


def assets(args):
    models = Path(args.models_root)
    dit = Path(args.dit) if args.dit else \
        models / "diffusion_models" / "MiniMaxH3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    te = Path(args.te) if args.te else \
        models / "text_encoders" / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
    missing = [str(p) for p in (dit, te) if not p.is_file()]
    return dit, te, missing


def check_assets_or_die(args):
    dit, te, missing = assets(args)
    if missing:
        say(f"REFUSED 资产缺件（不静默降级）：{missing}")
        return None
    return dit, te


def write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                          encoding="utf-8")
    say(f"WROTE {path}")


def scene_meta(args):
    return {"prompt": PROMPT, "size": SIZE, "frames": FRAMES, "steps": STEPS,
            "seeds": list(SEEDS), "sampler": "euler", "cfg": 1.0, "shift": SHIFT,
            "spark": "off", "quant": ["dit=int8", "text=int8"],
            "models_root": args.models_root}


def leg_tela_cli(args):
    got = check_assets_or_die(args)
    if got is None:
        return 2
    dit, te = got
    env, ram, cache_dir = common_env(args)
    out_dir = Path(args.raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tela = args.tela_exe
    runs, errors = [], []
    for seed in SEEDS:
        name = f"tela_ab1214_seed{seed}"
        out_path = out_dir / f"{name}.mp4"
        log_path = out_dir / f"{name}.log"
        cmd = [tela, "render",
               "--models", args.models_root,
               "--checkpoint", str(dit),
               "--text-encoder", str(te),
               "--quant", "dit=int8", "--quant", "text=int8",
               "--sampler", "euler", "--steps", str(STEPS), "--cfg", "1.0",
               "--shift", SHIFT, "--size", SIZE, "--frames", str(FRAMES),
               "--seed", str(seed), "--audio", "generate", "--spark", "off",
               "--lora", "none", "--prompt", PROMPT,
               "-o", str(out_path)]
        say(f"tela-cli seed={seed} -> {out_path.name}")
        t0 = time.perf_counter()
        with open(log_path, "w", encoding="utf-8", errors="replace") as log:
            rc = subprocess.run(cmd, cwd=str(out_dir), env=env, stdout=log,
                                stderr=subprocess.STDOUT).returncode
        wall = round(time.perf_counter() - t0, 3)
        rec = {"seed": seed, "rc": rc, "wall_seconds": wall, "log": str(log_path),
               "telemetry": telemetry_lines(log_path)}
        if rc == 0 and out_path.is_file():
            rec.update({"out": str(out_path), "out_bytes": out_path.stat().st_size,
                        "out_sha256": sha256_file(out_path)})
        else:
            errors.append({"seed": seed, "rc": rc, "log_tail": tail_lines(log_path)})
            say(f"seed={seed} FAILED rc={rc}（log 尾巴见 JSON）")
        runs.append(rec)
    payload = {"leg": "tela-cli", "stamp": stamp_now(), "scene": scene_meta(args),
               "env": {"H3_HOST_RAM_MB": env.get("H3_HOST_RAM_MB"), "TELA_CACHE": cache_dir,
                       "ram_avail_gb_at_start": ram},
               "runs": runs, "errors": errors}
    write_json(out_dir / f"provider_ab_tela_cli_{stamp_now()}.json", payload)
    return 1 if errors else 0


def leg_tela_serve(args):
    got = check_assets_or_die(args)
    if got is None:
        return 2
    dit, te = got
    env, ram, cache_dir = common_env(args)
    out_dir = Path(args.raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    port = args.serve_port or pick_port(18890)
    if not port:
        say("REFUSED 18890..18899 全被占")
        return 2
    base = f"http://127.0.0.1:{port}"
    serve_log = out_dir / f"tela_serve_{stamp_now()}.log"
    preload_off = (ram is not None and ram < 30)
    cmd = [args.tela_exe, "serve",
           "--models", args.models_root,
           "--checkpoint", str(dit),
           "--text-encoder", str(te),
           "--quant", "dit=int8", "--quant", "text=int8",
           "--lora", "none", "--spark", "off",
           "--steps", str(STEPS), "--shift", SHIFT, "--sampler", "euler", "--cfg", "1.0",
           "--listen", f"127.0.0.1:{port}"]
    if preload_off:
        cmd.append("--preload-codecs")
        cmd.append("off")
    say(f"tela-serve 起 {base}（preload_codecs={'off' if preload_off else '缺省on'}，"
        f"ram_avail={ram}GB）log={serve_log.name}")
    with open(serve_log, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(cmd, cwd=str(out_dir), env=env, stdout=log,
                                stderr=subprocess.STDOUT)
        runs, errors = [], []
        code3, free_body = None, None
        try:
            deadline = time.time() + 300
            ready = False
            while time.time() < deadline:
                code, body = http_json(f"{base}/readyz", timeout=10)
                if code == 200 and body.get("ready"):
                    ready = True
                    break
                if proc.poll() is not None:
                    break
                time.sleep(2)
            if not ready:
                errors.append({"stage": "readyz", "rc": proc.poll(),
                               "log_tail": tail_lines(serve_log)})
                say("REFUSED serve /readyz 300s 没就绪（log 尾巴见 JSON）")
                return 1
            for seed in SEEDS:
                body = {"prompt": PROMPT, "size": SIZE, "frames": FRAMES, "seed": seed,
                        "steps": STEPS, "sampler": "euler", "cfg": 1.0, "audio": "generate"}
                t0 = time.perf_counter()
                code, resp = http_json(f"{base}/v1/videos", body, timeout=60)
                if code not in (200, 202) or "id" not in resp:
                    errors.append({"seed": seed, "stage": "submit", "code": code, "resp": resp})
                    say(f"seed={seed} 提交失败 {code}")
                    continue
                job_id = resp["id"]
                status, progress, st = "queued", None, {}
                while time.perf_counter() - t0 < 2400:
                    time.sleep(2)
                    code2, st = http_json(f"{base}/v1/videos/{job_id}", timeout=30)
                    status = st.get("status", status)
                    progress = st.get("progress", progress)
                    if status in ("completed", "failed"):
                        break
                wall = round(time.perf_counter() - t0, 3)
                rec = {"seed": seed, "job_id": job_id, "status": status,
                       "submit_to_done_seconds": wall}
                if status == "completed":
                    mp4 = out_dir / f"tela_serve_seed{seed}.mp4"
                    with urllib.request.urlopen(f"{base}/v1/videos/{job_id}/content",
                                                timeout=300) as r, open(mp4, "wb") as f:
                        shutil.copyfileobj(r, f)
                    rec.update({"out": str(mp4), "out_bytes": mp4.stat().st_size,
                                "out_sha256": sha256_file(mp4)})
                    say(f"serve seed={seed} done {wall}s -> {mp4.name}")
                else:
                    errors.append({"seed": seed, "stage": "render", "status": status,
                                   "error": st.get("error")})
                runs.append(rec)
            code3, free_body = http_json(f"{base}/free", {}, timeout=120)
            say(f"POST /free -> {code3} {free_body}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
            say("serve 进程已收")
    payload = {"leg": "tela-serve", "stamp": stamp_now(), "scene": scene_meta(args),
               "env": {"H3_HOST_RAM_MB": env.get("H3_HOST_RAM_MB"), "TELA_CACHE": cache_dir,
                       "ram_avail_gb_at_start": ram, "preload_codecs": "off" if preload_off else "on"},
               "base": base, "serve_log": str(serve_log),
               "runs": runs, "errors": errors, "free": {"code": code3, "body": free_body}}
    write_json(out_dir / f"provider_ab_tela_serve_{stamp_now()}.json", payload)
    return 1 if errors else 0


def leg_comfyui(args):
    root = Path(args.comfy_root or os.environ.get("NEO_COMFY_ROOT", ""))
    if not root.is_dir():
        say(f"REFUSED ComfyUI 根不存在：{root or '（--comfy-root / NEO_COMFY_ROOT 没给）'}")
        return 2
    py = root / "python" / "python.exe"
    comfy_dir = root / "ComfyUI"
    if not py.is_file() or not (comfy_dir / "main.py").is_file():
        say(f"REFUSED 缺 {py} 或 {comfy_dir}\\main.py")
        return 2
    port = args.comfy_port or pick_port(8195)
    if not port:
        say("REFUSED 8195..8204 全被占")
        return 2
    base = f"http://127.0.0.1:{port}"
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    inst_log = raw_dir / f"comfyui_instance_{stamp_now()}.log"
    say(f"comfyui 起临时实例 {base}（隔离红线：不碰 8188/8191）log={inst_log.name}")
    with open(inst_log, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen([str(py), "main.py", "--port", str(port),
                                 "--listen", "127.0.0.1"],
                                cwd=str(comfy_dir), stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.time() + 300
            stats = None
            while time.time() < deadline:
                code, body = http_json(f"{base}/system_stats", timeout=10)
                if code == 200:
                    stats = body
                    break
                if proc.poll() is not None:
                    break
                time.sleep(2)
            if stats is None:
                say("REFUSED 实例 300s 没起（log 尾巴见 JSON）")
                return 1
            say(f"实例就绪：{json.dumps(stats.get('system', {}), ensure_ascii=False)[:200]}")
            t0 = time.perf_counter()
            bench_log = raw_dir / f"comfyui_baseline_{stamp_now()}.log"
            bench_cmd = [str(VENV_PY), "scripts/perf/comfyui_h3_baseline.py",
                         "--base", base, "--rounds", str(args.rounds),
                         "--label", "ab1214", "--out", str(ROOT / "reports" / "perf")]
            with open(bench_log, "w", encoding="utf-8", errors="replace") as blog:
                rc = subprocess.run(bench_cmd, cwd=str(ROOT), stdout=blog,
                                    stderr=subprocess.STDOUT).returncode
            bench_wall = round(time.perf_counter() - t0, 3)
            wrote = None
            for ln in bench_log.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.startswith("WROTE "):
                    wrote = ln[len("WROTE "):].strip()
            say(f"baseline rc={rc} {bench_wall}s -> {wrote}")
            payload = {"leg": "comfyui", "stamp": stamp_now(), "scene": scene_meta(args),
                       "instance": {"base": base, "port": port, "comfy_root": str(root),
                                    "system_stats": stats, "log": str(inst_log)},
                       "baseline": {"rc": rc, "wall_seconds": bench_wall,
                                    "json": wrote, "log": str(bench_log),
                                    "stdout_tail": tail_lines(bench_log)},
                       "errors": [] if rc == 0 else [{"rc": rc}]}
            write_json(raw_dir / f"provider_ab_comfyui_{stamp_now()}.json", payload)
            return rc
        finally:
            if proc.poll() is None:
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               capture_output=True)
                say("ComfyUI 实例进程树已收（taskkill /T /F）")


def build_parser():
    ap = argparse.ArgumentParser(description="第三方引擎 provider A/B 台架（tela / ComfyUI 腿）")
    ap.add_argument("leg", choices=("tela-cli", "tela-serve", "comfyui"))
    ap.add_argument("--models-root", default=os.environ.get("NEO_MODEL_ROOT") or r"F:\models")
    ap.add_argument("--tela-exe", default=str(Path(os.environ.get("LOCALAPPDATA", "")) /
                                              "tela" / "bin" / "tela.exe"))
    ap.add_argument("--dit", default="")
    ap.add_argument("--te", default="")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--raw-dir", default=str(ROOT / "reports" / "tela" / "raw"))
    ap.add_argument("--serve-port", type=int, default=0)
    ap.add_argument("--comfy-root", default="")
    ap.add_argument("--comfy-port", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=3)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not Path(args.tela_exe).is_file() and args.leg != "comfyui":
        say(f"REFUSED tela.exe 不在：{args.tela_exe}")
        return 2
    if args.leg == "tela-cli":
        return leg_tela_cli(args)
    if args.leg == "tela-serve":
        return leg_tela_serve(args)
    return leg_comfyui(args)


if __name__ == "__main__":
    raise SystemExit(main())