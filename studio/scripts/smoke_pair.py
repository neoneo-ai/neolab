"""手机配对链路验证：局域网监听档下的一次性令牌配对与鉴权。

用法：先起服务
  python -m neostudio.launcher --port 8765 --listen lan --no-handoff
再跑本脚本：python scripts/smoke_pair.py
"""
import json
import sys
import urllib.error
import urllib.parse
import urllib.request

LOOPBACK = "http://127.0.0.1:8765"
FAILED = []


def call(url: str, token: str | None = None, method: str = "GET", body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("X-Neo-Token", token)
    try:
        with urllib.request.urlopen(req, timeout=30) as res:
            return res.status, decode(res.read()), dict(res.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, decode(exc.read()), dict(exc.headers)
    except (urllib.error.URLError, OSError) as exc:
        # 服务不在（未启动 / 已停止 / 局域网口不通）：这是离线信号，不是判据失败
        return 0, {"error": {"code": "service_unreachable", "message": str(exc)}}, {}


def decode(raw: bytes):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # 配对落地页是 HTML：整段留着，断言要看的是页面尾部而不是头部。
        return {"_raw": raw.decode("utf-8", "replace")}



def code_of(body) -> str:
    return body.get("error", {}).get("code", "") if isinstance(body, dict) else ""


def check(name: str, ok: bool, detail: str = "") -> None:
    print(("  PASS  " if ok else "  FAIL  ") + name + ("  " + detail if detail else ""))
    if not ok:
        FAILED.append(name)


def main() -> int:
    print("== 手机配对链路验证 ==")

    status, pair, _ = call(f"{LOOPBACK}/studio/pair")
    if status == 0:
        # 服务不可达是离线信号，不是判据失败：干净退出，不给一屏 traceback
        print(f"  SKIP  服务不可达：{code_of(pair)} {str(pair)[:120]}")
        print("        先起服务再跑本脚本（python -m neostudio.launcher --port 8765 --listen lan --no-handoff）")
        return 2
    check("GET /studio/pair 200", status == 200, f"listen={pair.get('listen')}")
    check("局域网监听已开启（listen=lan + lan_ip 非空）",
          pair.get("listen") == "lan" and bool(pair.get("lan_ip")),
          f"lan_ip={pair.get('lan_ip')} lan_ips={pair.get('lan_ips')}")
    check("出码顺序按私网档位（192.168 → 10 → 172.16/12）",
          [pairing_rank(ip) for ip in pair.get("lan_ips", [])]
          == sorted(pairing_rank(ip) for ip in pair.get("lan_ips", [])),
          f"ranks={[pairing_rank(ip) for ip in pair.get('lan_ips', [])]}")
    check("长期直链含握手令牌（二维码里不放它）",
          "neo_token=" in pair.get("direct_url", ""),
          f"ttl={pair.get('ttl')}")

    port = urllib.parse.urlparse(pair["direct_url"]).port
    lan_base = f"http://{pair['lan_ip']}:{port}"

    status, issued, _ = call(f"{LOOPBACK}/studio/pair/token", method="POST", body={})
    check("POST /studio/pair/token 201 出一次性令牌", status == 201,
          f"expires_in={issued.get('expires_in')} single_use={issued.get('single_use')}")
    pair_url = issued.get("pair_url", "")
    check("二维码内容 = /pair?token=<一次性令牌>", "/pair?token=" in pair_url, pair_url)
    one_time = urllib.parse.parse_qs(urllib.parse.urlparse(pair_url).query).get("token", [""])[0]
    check("一次性令牌与长期握手令牌不是同一枚",
          bool(one_time) and one_time != pair.get("direct_url", "").split("neo_token=")[-1],
          f"len={len(one_time)}")

    status, page, headers = call(f"{lan_base}/pair?token={one_time}")
    check("手机侧扫码兑换 → 200 pair_ok", status == 200 and "pair_ok" in str(page),
          f"no-store={headers.get('Cache-Control')}")
    check("兑换页交出长期握手 token（手机侧此后走 ?neo_token=）",
          "neo_token=" in str(page))

    status, page, _ = call(f"{lan_base}/pair?token={one_time}")
    check("同一枚码扫第二次 → 403 pair_token_used",
          status == 403 and "pair_token_used" in str(page), f"status={status}")

    status, page, _ = call(f"{lan_base}/pair")
    check("无 token 打开配对页 → 403 pair_token_missing（错误码原样写在页面上）",
          status == 403 and "pair_token_missing" in str(page))

    status, body, _ = call(f"{lan_base}/studio/settings")
    check("局域网地址无令牌打数据路由 → 403 token_required",
          status == 403 and code_of(body) == "token_required",
          f"status={status} code={code_of(body)}")

    handoff = pair["direct_url"].split("neo_token=")[-1]
    status, body, _ = call(f"{lan_base}/engine/health", token=handoff)
    check("局域网地址带握手令牌 header → 200 ok",
          status == 200 and body.get("ok") is True,
          f"device={body.get('device')} vram={body.get('vram_free_mib')}MiB")

    status, body, _ = call(f"{LOOPBACK}/engine/health")
    check("回环地址无令牌放行（桌面壳与本机浏览器直连不受影响）",
          status == 200 and body.get("ok") is True)

    print("\n结果：" + ("全部通过" if not FAILED else f"{len(FAILED)} 项失败 -> {FAILED}"))
    return 1 if FAILED else 0


def pairing_rank(ip: str) -> int:
    if ip.startswith("192.168."):
        return 0
    if ip.startswith("10."):
        return 1
    if ip.startswith("172.16.") or ip.startswith("172.17."):
        return 2
    return 3


if __name__ == "__main__":
    sys.exit(main())
