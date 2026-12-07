"""aiohttp app 配置键（3.14 推荐 AppKey；裸字符串键会报 NotAppKeyWarning）。

单独成模块：service.py 与 stream.py 共用同一组键，避免循环 import。
"""
from pathlib import Path

from aiohttp import web

from neostudio import engine_link, pairing

API_KEY: web.AppKey = web.AppKey("api", object)
UNAVAILABLE_KEY: web.AppKey = web.AppKey("unavailable", dict)
TOKEN_KEY: web.AppKey = web.AppKey("token", str)
DIST_KEY: web.AppKey = web.AppKey("dist", Path)
HOST_KEY: web.AppKey = web.AppKey("host", str)
PORT_KEY: web.AppKey = web.AppKey("port", int)
PAIR_KEY: web.AppKey = web.AppKey("pairing", pairing.PairingStore)
# 引擎装配句柄（state / api / 逐段进度）：后台装配时 /engine/* 与 /studio/startup/* 都读这一份
ENGINE_KEY: web.AppKey = web.AppKey("engine_handle", engine_link.EngineHandle)
# 启动时那一份设置快照（数据目录 / 两个根 / 解释器 / 端口 / 监听）：设置页据此说「哪几格改了要重启才生效」
BOOT_CFG_KEY: web.AppKey = web.AppKey("boot_cfg", dict)


def engine_api_of(app):
    """引擎 api 的唯一读法：装配句柄优先，句柄没有才落 `app[API_KEY]` 那份。

    后台装配的 api 只落在句柄上（aiohttp 4 起，跑起来的 app 不能再写键），所有读 api 的
    口都走这里 —— 装配线程整份交回那一刻，`/engine/*`、队列 SSE、模型库同时转就绪。
    """
    handle = app.get(ENGINE_KEY)
    if handle is not None:
        return handle.api
    return app.get(API_KEY)


