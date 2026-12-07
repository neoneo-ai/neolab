"""桌面/Web 入口：后台装引擎 → bind 端口 → 写握手 + 就绪行（窗口先出）。

顺序是硬要求：握手与就绪行**不等引擎装配**（参考端 studio_app.py 只等 /version 就开窗）。
`engine_link.start_build` 立刻交回 starting 态句柄，装配在后台线程跑完；这段时间里
/engine/* 显式答 503 `engine_starting`（带阶段），启动页与顶栏把「启动中」与「已停止」分开摆。

两条就绪口径：
  `NEO_READY {json}`   给机器（app/desktop.py 逐行读 stdout，只认这行拿 host/port/token）
  握手文件             给 Tauri 壳（runtime/service-ready.json，壳读 port 后导航）

用法：
  python -m neostudio.launcher --port 8765
  python -m neostudio.launcher --port 8765 --listen 0.0.0.0   # 局域网监听
端口被占时由系统顺延（requested_port 留原值写进握手，壳读实际 port）。
"""
import argparse
import json
import socket
import sys

from aiohttp import web

from neostudio import __version__, engine_link, handoff, paths, settings
from neostudio.service import build_app
from neostudio.keys import BOOT_CFG_KEY, HOST_KEY, PORT_KEY, TOKEN_KEY



def port_busy(host: str, port: int) -> bool:
    """判「有没有人在听」只看端口：与原版桌面端口径一致。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((host if host != "0.0.0.0" else "127.0.0.1", port)) == 0


def pick_port(host: str, requested: int, tries: int = 20) -> int:
    # `--port 0`（桌面壳语义「系统给个端口」）在桌面口径里不是真的 0：握手与壳都要一个能直接打的
    # 端口，落回基准端口顺延探测。
    base = requested if requested > 0 else paths.DEFAULT_PORT
    for offset in range(tries):
        candidate = base + offset
        if not port_busy(host, candidate):
            return candidate
    raise SystemExit(f"端口 {base}..{base + tries - 1} 全部被占用")


def emit_ready(app, host: str, port: int, mode: str, requested_port: int,
               generation: int, handle: engine_link.EngineHandle) -> None:
    """就绪播报：一行给机器，一行给人看。

    `NEO_READY {json}` 是 app/desktop.py 唯一认的握手行（host/port/token 只在这行给）；
    Tauri 壳读的是同代际的握手文件（run/desktop_handoff.json）。端口是探测到的那一个
    （撞了顺延），握手只等 bind —— 引擎此刻多半还在后台装，照实说「starting」，
    绝不写「引擎未启动」（装配中不是既成事实）。
    """
    payload = {"host": host, "port": port,
               "token": app.get(TOKEN_KEY, ""),
               "generation": generation,
               "requested_port": requested_port,
               "listen": mode,
               "engine_state": handle.state}
    print("NEO_READY " + json.dumps(payload, ensure_ascii=False), flush=True)
    print(f"[neo-studio] http://{host}:{port}/  listen={mode}  engine_state={handle.state}",
          flush=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="neo-studio-launcher")
    p.add_argument("--host", default=None, help="显式绑定地址；缺省按设置里的 listen 档")
    p.add_argument("--listen", default=None, choices=["loopback", "lan"])
    p.add_argument("--port", type=int, default=paths.DEFAULT_PORT)
    p.add_argument("--device", default="cuda")
    p.add_argument("--token", default=None, help="桌面壳下发的握手 token（缺省自建）")
    p.add_argument("--no-handoff", action="store_true", help="浏览器直连模式：不写桌面握手")
    p.add_argument("--version", action="store_true")
    a = p.parse_args(argv)
    if a.version:
        print(f"neo-studio {__version__}")
        return

    paths.ensure_dirs()
    # 引擎 registry 在 import 期读 NEO_MODEL_ROOT：生效根必须在后台装配线程起来之前落进环境变量
    effective = paths.apply_engine_env()
    print(f"[neo-studio] 生效根：模型根={effective['model_root']}（来源 {paths.model_root_source()}）"
          f" 引擎仓库={paths.engine_lab_root()}（来源 {paths.engine_lab_source()}）", file=sys.stderr)
    handle = engine_link.start_build(device=a.device)   # 后台装配：端口与握手不等引擎
    token = a.token or handoff.new_token()

    # 监听档：设置页的 listen 决定绑回环还是全部网卡。放开局域网时回环一起带上 ——
    # 桌面壳跳的是 127.0.0.1，不带回环的话本机窗口打不开。
    cfg = paths.load_config()
    mode = a.listen or cfg.get("listen", "loopback")
    host = a.host or ("0.0.0.0" if mode == "lan" else "127.0.0.1")

    app = build_app(handle, token=token)
    # 端口先探测定下（撞了顺延），app[PORT_KEY] 必须是实际监听的那个 —— 握手、就绪行与启动页
    # 读的端口要与真实监听一致，壳接上就能直接打接口。
    port = pick_port(host, a.port)
    app[HOST_KEY] = host
    app[PORT_KEY] = port
    # 启动快照：设置页据此逐格说「这一格改了，要重启才生效」（不假装当场生效）
    app[BOOT_CFG_KEY] = settings.boot_snapshot(cfg)

    # 握手与就绪行在 on_startup 里出：那时端口已 bind，壳接上就能直接打接口
    # （旧写法在 bind 之前写握手，窗口抢在端口之前出现，第一发请求就是「连接被拒」）。
    async def _handoff_on_startup(_app):
        generation = 0
        if not a.no_handoff:
            payload = handoff.write_handoff(port=port, requested_port=a.port, token=token)
            generation = int(payload.get("generation", 0))
            print(f"[neo-studio] handoff generation={generation} port={port}", flush=True)
        emit_ready(_app, host, port, mode, a.port, generation, handle)

    app.on_startup.append(_handoff_on_startup)
    web.run_app(app, host=host, port=port, print=None)



if __name__ == "__main__":
    main()
