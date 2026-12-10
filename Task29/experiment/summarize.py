#!/usr/bin/env python3
"""Task30: сводная таблица по experiment/stage*.json (результаты /api/quizrun)."""
import json, sys, glob, os

rows = []
for path in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "stage*.json"))):
    try:
        d = json.load(open(path))
    except Exception as e:
        print(f"!! {os.path.basename(path)}: {e}")
        continue
    for r in d.get("runs", []):
        s = r["summary"]
        ram_gb = r.get("ram_bytes_max", s.get("ram_bytes_max", 0)) / 1e9
        rows.append({
            "file": os.path.basename(path).replace("stage", "").replace(".json", ""),
            "model": r.get("model") or d.get("model") or "?",
            "ctx": r.get("num_ctx") or d.get("num_ctx") or "-",
            "prompt": r.get("prompt") or d.get("prompt") or "default",
            "budget": r.get("budget_chars"),
            "correct": f"{s['correct']}/{s['total']}",
            "ttft_s": round(s.get("ttft_ms_avg", 0) / 1000, 1),
            "tok_s": round(s.get("tok_per_sec_avg", 0), 1),
            "ram_gb": round(ram_gb, 2),
            "t_min": round(s.get("time_ms", 0) / 60000, 1),
        })

if not rows:
    print("Нет данных.")
    sys.exit(0)

hdr = ["file", "model", "ctx", "prompt", "budget", "correct", "ttft_s", "tok_s", "ram_gb", "t_min"]
w = {h: max(len(h), *(len(str(r[h])) for r in rows)) for h in hdr}
print(" | ".join(h.ljust(w[h]) for h in hdr))
print("-+-".join("-" * w[h] for h in hdr))
for r in rows:
    print(" | ".join(str(r[h]).ljust(w[h]) for h in hdr))
print(f"\nВсего прогонов: {len(rows)}")
