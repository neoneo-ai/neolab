"""依赖同步守卫：constraints/gpu-deps.txt ↔ engine[gpu] 两处逐项一致。

为什么存在：monorepo 里引擎 `[gpu]` extra 声明一份 GPU 依赖，根上再钉一份 constraints。
同一张清单两处各写各的、哪天漂了就是「在我机器上能跑」——安装口径
`pip install -c constraints/gpu-deps.txt -e engine[gpu]` 以 constraints 为准，extra 必须与它逐项相同。

历史注记：阶段 2 之前还有第三处 `studio[engine]`（Python 服务栈进程内直连引擎用）。
Node 宿主退役 Python 栈后那一处消失，守卫收敛为两处。

用法：直接跑，退出码即判据（0 = 一致，1 = 有漂移，差异逐条打出来）。

解析用 tomllib（py3.11+ 内置）：判据跑在系统 py3.13 上。
"""
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONSTRAINTS = ROOT / "constraints" / "gpu-deps.txt"
SOURCES = (
    ("engine[gpu]", ROOT / "engine" / "pyproject.toml", "gpu"),
)


def _parse_constraints() -> list[str]:
    """constraints 文件 -> 规格列表（整行注释与空行不算条目）。"""
    specs = []
    for raw in CONSTRAINTS.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            specs.append(line)
    return specs


def _parse_extra(pyproject: Path, key: str) -> list[str]:
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    return list(data["project"]["optional-dependencies"][key])


def main() -> int:
    if not CONSTRAINTS.is_file():
        print(f"FAIL: constraints 文件缺失：{CONSTRAINTS}")
        return 1
    constraints = _parse_constraints()
    print(f"  constraints/gpu-deps.txt: {len(constraints)} 项")
    problems = []
    for label, path, key in SOURCES:
        if not path.is_file():
            problems.append(f"{label} 找不到 pyproject：{path}")
            continue
        specs = _parse_extra(path, key)
        print(f"  {label}: {len(specs)} 项")
        missing = [s for s in constraints if s not in specs]
        extra = [s for s in specs if s not in constraints]
        if missing:
            problems.append(f"{label} 缺 {missing}（constraints 有、它没有）")
        if extra:
            problems.append(f"{label} 多 {extra}（它有、constraints 没有）")
    if problems:
        for problem in problems:
            print(f"FAIL: {problem}")
        return 1
    # 输出保持 GBK 控制台可编码（控制台代码页不是 UTF-8 时 UnicodeEncodeError 会吞掉退出码语义）
    print("OK: constraints / engine[gpu] 两处逐项一致")
    return 0


if __name__ == "__main__":
    sys.exit(main())