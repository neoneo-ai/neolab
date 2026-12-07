"""GPU 门禁：判定现在能不能跑真跑（Tier C）。

判定标准（写死在这里，别靠人肉看 nvidia-smi）：
  空闲显存 >= 8192 MiB 且 利用率 < 20%  →  GO（exit 0）
  否则                                    →  NO-GO（exit 1）

用法：
    python tools/gpu_gate.py            # 看判定
    python tools/gpu_gate.py && python scripts/harness/m6_engine_smoke.py
"""
import subprocess
import sys

FREE_MIN_MIB = 8192   # 完整 DiT 上卡 ~20GB，留 8GB 是「能跑小图冒烟」的下限
UTIL_MAX_PCT = 20

QUERY = ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
         "--format=csv,noheader,nounits"]


def probe():
    out = subprocess.check_output(QUERY, text=True).strip()
    rows = []
    for line in out.splitlines():
        idx, name, util, used, total = [x.strip() for x in line.split(",")]
        rows.append({"idx": idx, "name": name, "util": int(util),
                     "used": int(used), "total": int(total),
                     "free": int(total) - int(used)})
    return rows


def main():
    rows = probe()
    go = True
    for r in rows:
        ok = r["free"] >= FREE_MIN_MIB and r["util"] < UTIL_MAX_PCT
        go = go and ok
        print("GPU{idx} {name}: util={util}% used={used}/{total}MiB free={free}MiB -> {verdict}".format(
            verdict="OK" if ok else "BUSY", **r))
    if not go:
        print("\nNO-GO：显存门禁未放行，只跑 Tier A（pytest）+ Tier B（import 冒烟），不跑真跑。")
        try:
            apps = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                 "--format=csv,noheader"], text=True).strip()
            print("占用进程：")
            print(apps)
        except Exception as exc:  # 占用进程只是提示，取不到不影响判定
            print(f"（占用进程查询失败：{exc}）")
        return 1
    print("\nGO：显存门禁放行，可跑 Tier C（m6_engine_smoke / m6_bench）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
