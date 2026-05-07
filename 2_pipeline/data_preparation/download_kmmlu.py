# -*- coding: utf-8 -*-
"""Download KMMLU data from HuggingFace API."""
import json, urllib.request, os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
out_dir = ROOT / "1_data" / "kmmlu_150"
out_dir.mkdir(parents=True, exist_ok=True)

configs = [
    "Korean-History", "Law", "Economics", "Computer-Science", "Psychology",
    "Education", "Marketing", "Management", "Political-Science-and-Sociology",
    "Health", "Chemistry", "Biology", "Ecology", "Social-Welfare", "Taxation"
]

all_items = []
for cfg in configs:
    url = f"https://datasets-server.huggingface.co/rows?dataset=HAERAE-HUB/KMMLU&config={cfg}&split=test&offset=0&length=100"
    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
            rows = data.get("rows", [])
            for r in rows:
                item = r["row"]
                item["config"] = cfg
                all_items.append(item)
            print(f"{cfg}: {len(rows)} items")
    except Exception as e:
        print(f"{cfg}: Error - {e}")

with open(out_dir / "kmmlu_raw.json", "w", encoding="utf-8") as f:
    json.dump(all_items, f, ensure_ascii=False, indent=2)

print(f"\nTotal: {len(all_items)} items saved")
