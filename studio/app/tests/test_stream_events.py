"""作业事件流的载荷口径（M16 续）：`progress` 在终态必须带产物。

出图 / 出片页的结果区认的是「第一个带产物的终态事件」。壳在终态那一拍**先发 `progress`
再发 `final`**（`stream.py:78-86`），`progress` 那份是 `_snapshot_fields` 投的——
它历史上把 `artifacts` 剥了，页面一看见 "succeeded" 就关流，于是永远只吃到没有产物那一份：
状态落成「已完成 · 0 张」、舞台空着，图在库与队列面板里躺着（2026-12-04 实机踩到）。
这一条把载荷口径钉住：终态的 progress 带产物，非终态不带（引擎只在终态才交回 artifacts）。
"""
from neostudio.stream import TERMINAL, _snapshot_fields

_MEDIA = [
    "engine_z_image_1024x1024_5.png",
    "engine_z_image_1024x1024_5.json",
]


def _snap(**over):
    base = {
        "id": "j-1",
        "status": "running",
        "stage": "sampling",
        "step": 4,
        "steps": 9,
        "kind": "image",
        "family": "z_image",
        "metrics": {},
    }
    base.update(over)
    return base


def test_terminal_progress_carries_artifacts():
    """成功那一拍的 progress 必带 artifacts：页面靠这一份铺图（不带就得等 final）。"""
    fields = _snapshot_fields(_snap(status="succeeded", artifacts=list(_MEDIA)))
    assert fields["artifacts"] == _MEDIA


def test_running_progress_has_no_artifacts_key():
    """非终态没有产物可交（引擎只在终态塞 artifacts，jobs.py:346）：载荷不因此变大。"""
    fields = _snapshot_fields(_snap())
    assert "artifacts" not in fields


def test_progress_fields_keep_the_core_projection():
    """投出来的键不跑偏：页面与队列面板吃的是这一套形状（`tasks-view.JobSnapshot` 同源）。"""
    fields = _snapshot_fields(_snap(status="succeeded", artifacts=list(_MEDIA)))
    assert set(fields) >= {"id", "status", "stage", "step", "steps", "kind", "family", "metrics"}
    assert "result" not in fields          # result 整块不进事件，进事件的是产物名那几串


def test_terminal_set_matches_engine_contract():
    """终态三字与引擎一致（`jobs.py:TERMINAL`）：壳认多了会提前收流，认少了页面等不到收口。"""
    assert TERMINAL == {"succeeded", "failed", "cancelled"}
