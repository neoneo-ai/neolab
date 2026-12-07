"""手机配对：一次性令牌 + 局域网网卡排序。

口径逐条对 docs/web.md「手机配对」：
- 二维码里放的是 `http://<局域网 IP>:<端口>/pair?token=<一次性令牌>`，**不是**长期握手 token。
- 令牌 5 分钟过期、用过即作废（截图/转发出去的码不会一直有效）。
- 手机侧打开配对页验中令牌后，才拿到长期握手 token（前端 `?neo_token=` 通道）。
- 出码地址按私网档位排序（192.168 → 10 → 172.16/12），名字带 `vEthernet` / `Hyper-WSL` /
  `Loopback` 的虚拟网卡压到最后，169.254 链路本地与公网地址不出码。
"""
import ipaddress
import re
import secrets
import socket
import subprocess
import threading
import time

TTL_SECONDS = 300
MAX_OUTSTANDING = 32  # 只发不用会攒码，封顶后强制淘汰最旧的
VIRTUAL_HINTS = ("vethernet", "hyper-wsl", "hyper-v", "loopback", "v-box", "vbox", "wsl")
IPV4 = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")


class PairingError(Exception):
    """配对显式失败：code 原样上屏，不静默换成长期链接。"""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class PairingStore:
    """一次性配对令牌仓库（进程内，重启即失效 —— 配对本来就是即时动作）。"""

    def __init__(self, ttl: int = TTL_SECONDS, cap: int = MAX_OUTSTANDING):
        self._ttl = ttl
        self._cap = cap
        self._issued: dict[str, float] = {}
        self._used: dict[str, float] = {}
        self._lock = threading.Lock()

    @property
    def ttl(self) -> int:
        return self._ttl

    def _prune(self) -> None:
        now = time.time()
        for token, expires_at in list(self._issued.items()):
            if expires_at <= now:
                self._issued.pop(token, None)
        for token, expires_at in list(self._used.items()):
            if expires_at <= now:
                self._used.pop(token, None)
        while len(self._issued) >= self._cap:
            oldest = min(self._issued.items(), key=lambda kv: kv[1])[0]
            self._issued.pop(oldest, None)

    def issue(self) -> dict:
        with self._lock:
            self._prune()
            token = secrets.token_hex(16)
            expires_at = time.time() + self._ttl
            self._issued[token] = expires_at
            return {
                "pair_token": token,
                "expires_in": self._ttl,
                "expires_at": round(expires_at, 3),
                "single_use": True,
            }

    def redeem(self, token: str) -> dict:
        """验中即作废：用过的码单独报 pair_token_used，与「从来没这枚码」分开。"""
        with self._lock:
            if not token:
                raise PairingError("pair_token_missing", "配对链接缺少 token 参数")
            if token in self._used:
                raise PairingError("pair_token_used", "该配对令牌已使用过，请重新出码")
            expires_at = self._issued.get(token)
            if expires_at is None:
                raise PairingError("pair_token_invalid", "配对令牌不存在（服务重启后旧码一律作废）")
            del self._issued[token]
            self._used[token] = expires_at
            if expires_at <= time.time():
                raise PairingError("pair_token_expired", "配对令牌已过期，请重新出码")
            return {"pair_token": token, "remaining": round(expires_at - time.time(), 3)}



def range_rank(ip: str) -> int:
    """私网档位排序键：192.168 → 10 → 172.16/12 → 其余私网。非私网与链路本地返回 -1（不出码）。"""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return -1
    if addr.is_loopback or not addr.is_private:
        return -1
    if ip.startswith("169.254."):
        return -1
    if ip.startswith("192.168."):
        return 0
    if ip.startswith("10."):
        return 1
    if ip.startswith("172.16.") or ip.startswith("172.17."):
        return 2
    return 3


def order_candidates(candidates: list[tuple[str, str]], preferred: str = "") -> list[str]:
    """(ip, 网卡名) → 出码顺序。虚拟网卡压到最后；preferred（默认路由出口）同档内置顶。"""
    scored: list[tuple[int, int, int, str]] = []
    for ip, name in candidates:
        rank = range_rank(ip)
        if rank < 0:
            continue
        lowered = (name or "").lower()
        virtual = 1 if any(hint in lowered for hint in VIRTUAL_HINTS) else 0
        scored.append((virtual, rank, 0 if ip == preferred else 1, ip))
    scored.sort(key=lambda item: (item[0], item[1], item[2], _ip_sort_key(item[3])))
    seen: list[str] = []
    for _, _, _, ip in scored:
        if ip not in seen:
            seen.append(ip)
    return seen


def _ip_sort_key(ip: str) -> tuple:
    try:
        return tuple(int(part) for part in ip.split("."))
    except ValueError:
        return (999, 999, 999, 999)


def adapter_names() -> dict[str, str]:
    """IP → 网卡名（尽力而为）：Windows 下取 ipconfig，取不到就返回空表，排序退化成纯 IP 档位。"""
    try:
        raw = subprocess.run(["ipconfig"], capture_output=True, check=False).stdout
    except OSError:
        return {}
    for encoding in ("utf-8", "gbk", "cp936", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        return {}
    mapping: dict[str, str] = {}
    current = ""
    for line in text.splitlines():
        stripped = line.strip()
        # 适配器标题行：英文 "adapter"，中文「适配器」，都认。
        if "adapter" in stripped.lower() or "适配器" in stripped:
            current = stripped
            continue
        for ip in IPV4.findall(stripped):
            if ip not in mapping:
                mapping[ip] = current
    return mapping


def local_ips() -> tuple[list[str], str]:
    """本机 IPv4 候选 + 默认路由出口 IP（探测失败返回空串）。"""
    ips: list[str] = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    preferred = ""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("8.8.8.8", 80))
        preferred = probe.getsockname()[0]
        if preferred not in ips:
            ips.append(preferred)
    except OSError:
        preferred = ""
    finally:
        probe.close()
    return ips, preferred


def lan_candidates() -> list[str]:
    """出码顺序表（网卡名感知）。"""
    ips, preferred = local_ips()
    names = adapter_names()
    return order_candidates([(ip, names.get(ip, "")) for ip in ips], preferred=preferred)


def primary_lan_ip() -> str:
    """主出码地址：局域网监听开着才有，取顺序表第一个。"""
    candidates = lan_candidates()
    return candidates[0] if candidates else ""
