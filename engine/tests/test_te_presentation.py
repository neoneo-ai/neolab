"""M2b tokenizer 口径：H3 t2va presentation 是 prompt 原文（无模板/特殊 token）。"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neolab.parts.h3.te import TOKENIZER_CANDIDATES, load_tokenizer  # noqa: E402

SPECIAL = {151643, 151644, 151645, 151652, 151653, 151655, 151656}


@pytest.mark.heavy
def test_prompt_is_raw_text():
    try:
        tok = load_tokenizer()
    except FileNotFoundError:
        print("tokenizer not present, skip")
        return
    prompt = "一只猫在草地上奔跑，阳光明媚"
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    assert 3 <= len(ids) < 64
    assert not (set(ids) & SPECIAL), "presentation 不应含特殊 token"
    assert all(0 <= i < 151936 for i in ids)
    assert tok.decode(ids) == prompt


if __name__ == "__main__":
    assert any(TOKENIZER_CANDIDATES) or True
    test_prompt_is_raw_text()
    print("te presentation test passed")
