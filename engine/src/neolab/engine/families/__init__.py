"""家族插件包：import 即注册。加一个家族 = 加一个插件文件 + 在这里 import。

核心（`registry`/`api`/`manifest`/`image`/`sampler`）只 import 本包的 `base`，
不 import 具体家族、不写家族名。`tests/test_engine_families.py` 守这条。
"""
from neolab.engine.families.base import (Capabilities, EngineError, FAMILIES, FamilySpec,
                                          LatentSpec, RoleSpec, SamplingSpec,
                                          capability_matrix, detect_family, get_family,
                                          register)
from neolab.engine.families.krea2 import KREA2
from neolab.engine.families.minimaxh3 import MINIMAXH3
from neolab.engine.families.moss import MOSS
from neolab.engine.families.qwen21 import QWEN21
from neolab.engine.families.z_image import ZIMAGE

__all__ = ["Capabilities", "EngineError", "FAMILIES", "FamilySpec", "KREA2", "LatentSpec",
           "MINIMAXH3", "MOSS", "QWEN21", "RoleSpec", "SamplingSpec", "ZIMAGE",
           "capability_matrix", "detect_family", "get_family", "register"]
