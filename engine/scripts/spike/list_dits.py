"""列出大体积 dit 候选（M2 心跳选模用）。"""
import json
import sys
from pathlib import Path

rows = json.load(open(Path(__file__).resolve().parents[2] / "reports" / "model_index.json", encoding="utf-8"))
for r in rows:
    if r["family"] == "dit" and "minimax" in r["path"].lower() and r["size_gb"] > 30:
        print(f"{r['size_gb']:7.1f}GB  {r['format_hint']:14s} {r['path']}")
