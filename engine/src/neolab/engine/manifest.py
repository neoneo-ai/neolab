"""manifest（M6-P0 / M7）：家族 × 能力矩阵 × 请求契约。Neo-Studio 的技能开关只读这张表。

出厂档（每个家族一格 `default_quant`）由**家族侧**算（`families/base.py:default_quant_for`：
出厂件的 header 码制事实 -> 请求档词表里的那一档），核心侧只把家族交上来的那一格写进契约。
口径：`quant_formats` 是**合法词表**、不表意出厂值，前端曾一律取 `quant_formats[0]`（各家第一档
都写 int8），Z-Image 的出厂件是整权重 bf16 —— 首发就撞 `quant_file_mismatch`（引擎显式拒，
拒得对，是 UI 填错值）。家族名/角色码制名都不进核心文件（R1 与角色字面量守卫执法）。
"""
from neolab.engine.families.base import FAMILIES, capability_matrix, default_quant_for
from neolab.engine.registry import ROLE_DIRS
from neolab.engine.sampler import STEP_KERNELS
from neolab.engine.schema import (UNSUPPORTED_NODES, REF_LIMITS, GenerateRequest,
                                  VideoRequest)

ENGINE_VERSION = "1.2"


def manifest():
    return {
        "version": ENGINE_VERSION,
        "families": {s.id: dict(s.to_dict(), default_quant=default_quant_for(s))
                     for s in sorted(FAMILIES.values(), key=lambda s: s.id)},
        "capabilities": capability_matrix(),
        "roles": {r: dirs for r, dirs in ROLE_DIRS.items()},
        "kernels": sorted(STEP_KERNELS),
        "nodes_unsupported": list(UNSUPPORTED_NODES),
        "request_fields": list(GenerateRequest.__dataclass_fields__),
        # 视频契约（M7）：字段清单 + 作业类型 + 参考面上限 + 家族媒体位（image/video）
        "video_request_fields": list(VideoRequest.__dataclass_fields__),
        "job_kinds": ["image", "video"],
        "ref_limits": dict(REF_LIMITS),
        "media": {s.id: s.media for s in sorted(FAMILIES.values(), key=lambda s: s.id)},
    }
