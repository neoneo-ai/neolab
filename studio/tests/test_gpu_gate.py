"""冒烟 GPU 闸判据（M9c）：默认不跑生成，`--gpu` 请求了还要探到空闲才跑。

口径：闸是开发侧的东西，判据不碰真显卡 —— 探针一律用假的顶替。
这里钉的是**决策形状**：什么时候 run=True、什么时候 SKIP、note 上屏说什么。
"""
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import gpu_gate  # noqa: E402


IDLE_ROW = "NVIDIA GeForce RTX 5090, 6, 15336, 24455, 9119"
BUSY_UTIL_ROW = "NVIDIA GeForce RTX 5090, 88, 20000, 24455, 4455"
BUSY_FREE_ROW = "NVIDIA GeForce RTX 5090, 3, 22000, 24455, 2455"


def _fake_probe(payload):
    """造一个探针：payload 是异常时抛出（模拟 nvidia-smi 起不动），否则按它回。"""
    def probe_fn():
        if isinstance(payload, Exception):
            raise payload
        return payload
    return probe_fn


def _idle_probe():
    return {"ok": True, "gpus": gpu_gate.parse_smi_rows(IDLE_ROW), "reason": ""}


# --- parse_smi_rows ---

def test_parse_smi_rows_valid_csv():
    assert gpu_gate.parse_smi_rows(IDLE_ROW) == [
        {"name": "NVIDIA GeForce RTX 5090", "util_pct": 6,
         "used_mib": 15336, "total_mib": 24455, "free_mib": 9119}]


def test_parse_smi_rows_multi_gpu():
    gpus = gpu_gate.parse_smi_rows(IDLE_ROW + "\n" + BUSY_FREE_ROW)
    assert len(gpus) == 2 and gpus[1]["free_mib"] == 2455


def test_parse_smi_rows_drops_malformed_rows():
    """坏行只丢不崩：全丢就是「探不到」，由 probe 翻成 ok=False。"""
    junk = "\n".join(["", "   ", "not, a, gpu, row, here", "GPU, 5, 100, 24455",
                      "GPU, abc, 100, 200, 100"])
    assert gpu_gate.parse_smi_rows(junk) == []
    assert gpu_gate.parse_smi_rows("") == []
    assert gpu_gate.parse_smi_rows(None) == []


def test_parse_smi_rows_keeps_good_row_among_junk():
    gpus = gpu_gate.parse_smi_rows("junk row\n" + IDLE_ROW)
    assert len(gpus) == 1 and gpus[0]["util_pct"] == 6


# --- probe 探不到 ---

def test_probe_missing_nvidia_smi_is_not_idle():
    """nvidia-smi 不在场 = 探不到，绝不猜空闲。"""
    def runner(cmd, **kwargs):
        raise FileNotFoundError(2, "nvidia-smi not found")

    got = gpu_gate.probe(runner=runner)
    assert got["ok"] is False and got["gpus"] == []
    assert "nvidia-smi" in got["reason"]


def test_probe_nonzero_exit_is_not_idle():
    class Done:
        returncode = 1
        stdout = ""
        stderr = "Driver Not Loaded"

    got = gpu_gate.probe(runner=lambda cmd, **kwargs: Done())
    assert got["ok"] is False and "Driver Not Loaded" in got["reason"]


def test_probe_unparseable_output_is_not_idle():
    class Done:
        returncode = 0
        stdout = "no gpu here"
        stderr = ""

    got = gpu_gate.probe(runner=lambda cmd, **kwargs: Done())
    assert got["ok"] is False and "认不出" in got["reason"]


def test_probe_ok_shape_on_good_output():
    class Done:
        returncode = 0
        stdout = IDLE_ROW + "\n"
        stderr = ""

    got = gpu_gate.probe(runner=lambda cmd, **kwargs: Done())
    assert got["ok"] is True and got["gpus"][0]["free_mib"] == 9119


# --- busy_reason ---

def test_busy_reason_idle_when_low_util_and_enough_free():
    assert gpu_gate.busy_reason(gpu_gate.parse_smi_rows(IDLE_ROW)) == ""


def test_busy_reason_util_over_line():
    reason = gpu_gate.busy_reason(gpu_gate.parse_smi_rows(BUSY_UTIL_ROW))
    assert "利用率 88%" in reason and "≥ 20%" in reason


def test_busy_reason_util_on_line_counts_as_busy():
    """越线是「≥」不是「>」：正好压线就是有人在跑活。"""
    assert gpu_gate.busy_reason([{"name": "G", "util_pct": 20, "free_mib": 20000}]) != ""


def test_busy_reason_free_vram_under_line():
    reason = gpu_gate.busy_reason(gpu_gate.parse_smi_rows(BUSY_FREE_ROW))
    assert "空闲显存 2455 MiB" in reason and "< 8000 MiB" in reason



def test_busy_reason_first_busy_card_wins():
    """多卡里有一张忙就当忙 —— 出图不挑卡，闸不赌调度器会挑哪张。"""
    gpus = gpu_gate.parse_smi_rows(BUSY_FREE_ROW + "\n" + IDLE_ROW)
    assert "2455 MiB" in gpu_gate.busy_reason(gpus)


def test_busy_reason_env_threshold_override(monkeypatch):
    monkeypatch.setenv("NEO_SMOKE_GPU_UTIL_MAX", "3")
    assert "利用率 6%" in gpu_gate.busy_reason(gpu_gate.parse_smi_rows(IDLE_ROW))
    # 利用率那条线放回默认，只留显存那条线越界 —— 两条线各自独立生效
    monkeypatch.delenv("NEO_SMOKE_GPU_UTIL_MAX")
    monkeypatch.setenv("NEO_SMOKE_GPU_FREE_MIN", "30000")
    assert "空闲显存 9119 MiB" in gpu_gate.busy_reason(gpu_gate.parse_smi_rows(IDLE_ROW))


def test_busy_reason_garbage_env_keeps_default(monkeypatch):
    """阈值写错字不许把闸拆成 0 阈值（那等于没闸）。"""
    monkeypatch.setenv("NEO_SMOKE_GPU_UTIL_MAX", "abc")
    monkeypatch.setenv("NEO_SMOKE_GPU_FREE_MIN", "-5")
    assert gpu_gate.busy_reason(gpu_gate.parse_smi_rows(IDLE_ROW)) == ""


# --- gpu_requested ---

def test_gpu_requested_default_off():
    assert gpu_gate.gpu_requested(argv=[], env={}) is False


def test_gpu_requested_by_flag():
    assert gpu_gate.gpu_requested(argv=["--gpu"], env={}) is True
    assert gpu_gate.gpu_requested(argv=["http://127.0.0.1:8765", "--gpu"], env={}) is True


def test_gpu_requested_by_env():
    for value in ("1", "true", "TRUE", "yes", "on", "y"):
        assert gpu_gate.gpu_requested(argv=[], env={"NEO_SMOKE_GPU": value}) is True
    for value in ("", "0", "false", "nope"):
        assert gpu_gate.gpu_requested(argv=[], env={"NEO_SMOKE_GPU": value}) is False



# --- gate 决策 ---

def test_gate_default_skips_generation():
    """自动冒烟：没请求就是 run=False，探针根本不该被调用。"""
    calls = []

    def probe_fn():
        calls.append(1)
        return _idle_probe()

    got = gpu_gate.gate(argv=[], env={}, probe_fn=probe_fn)
    assert got["want"] is False and got["run"] is False
    assert calls == []
    assert "--gpu" in got["note"]


def test_gate_requested_but_probe_failed_skips():
    got = gpu_gate.gate(argv=["--gpu"], env={},
                        probe_fn=_fake_probe({"ok": False, "gpus": [], "reason": "没装 nvidia-smi"}))
    assert got["want"] is True and got["run"] is False
    assert "没装 nvidia-smi" in got["note"]


def test_gate_requested_but_busy_skips():
    def probe_fn():
        return {"ok": True, "gpus": gpu_gate.parse_smi_rows(BUSY_UTIL_ROW), "reason": ""}

    got = gpu_gate.gate(argv=["--gpu"], env={}, probe_fn=probe_fn)
    assert got["want"] is True and got["run"] is False
    assert "GPU 忙" in got["note"] and "利用率 88%" in got["note"]


def test_gate_requested_and_idle_runs():
    got = gpu_gate.gate(argv=["--gpu"], env={}, probe_fn=_idle_probe)
    assert got["want"] is True and got["run"] is True
    assert "GPU 空闲" in got["note"] and "RTX 5090" in got["note"]


def test_gate_env_request_same_as_flag():
    got = gpu_gate.gate(argv=[], env={"NEO_SMOKE_GPU": "1"}, probe_fn=_idle_probe)
    assert got["want"] is True and got["run"] is True


def test_gate_note_always_a_string_for_printing():
    """note 是上屏那一行：任何分支都得有，冒烟脚本不许自己拼。"""
    cases = [
        gpu_gate.gate(argv=[], env={}, probe_fn=_idle_probe),
        gpu_gate.gate(argv=["--gpu"], env={}, probe_fn=_fake_probe(OSError("boom"))),
        gpu_gate.gate(argv=["--gpu"], env={}, probe_fn=_idle_probe),
    ]
    for got in cases:
        assert isinstance(got.get("note"), str) and got["note"].strip()
        assert set(got) >= {"want", "run", "note"}
