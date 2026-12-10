#!/bin/zsh
# Task30: этапы 1b/2/3 — полностью автономная цепочка.
# 1b) qwen3:4b-instruct (non-thinking) при ctx=8192, default
# 2) num_ctx 2048/16384 на лучшей модели этапа 1 (+ уже имеющийся 8192)
# 3) prompt compact/strict на лучшей модели + лучшем ctx
# Выбор лучшего — python3 по JSON (correct DESC, затем time ASC).
cd /Users/milkinatatyana/ai-chat-go/Task29 || exit 1
mkdir -p experiment

post() { # $1 = json body, $2 = out file
  curl -s -X POST http://127.0.0.1:5290/api/quizrun -H 'Content-Type: application/json' -d "$1" -o "$2"
}

echo "=== STAGE1B: qwen3:4b-instruct ==="
post '{"limit":10,"budgets":[12000],"model":"qwen3:4b-instruct","num_ctx":8192,"prompt":"default","validator":"deepseek-flash"}' \
  experiment/stage1_qwen3-4b-instruct.json

# Выбор лучшей модели этапа 1 (4 кандидата) — correct DESC, time ASC
read MODEL BEST1 <<EOF
$(python3 - <<'PY'
import json, glob, sys
best = None
for p in sorted(glob.glob("experiment/stage1_*.json")):
    try:
        r = json.load(open(p))["runs"][0]; s = r["summary"]
        cand = (s["correct"], -s["time_ms"], r.get("model"))
        if best is None or cand > best[0]:
            best = (cand, r["model"])
    except Exception as e:
        print(f"WARN {p}: {e}", file=sys.stderr)
print(best[1] if best else "qwen3:4b-instruct", best[0][0] if best else -1)
PY
)
EOF
[ -z "$MODEL" ] && MODEL="qwen3:4b-instruct"
echo "=== BEST MODEL: $MODEL (correct=$BEST1) ==="

# Этап 2: ctx 2048 и 16384 (8192 уже есть в stage1_<model>.json)
for c in 2048 16384; do
  echo "=== STAGE2 ctx=$c model=$MODEL ==="
  post "{\"limit\":10,\"budgets\":[12000],\"model\":\"$MODEL\",\"num_ctx\":$c,\"prompt\":\"default\",\"validator\":\"deepseek-flash\"}" \
    "experiment/stage2_ctx${c}.json"
done

# Лучший ctx: сравниваем stage2_* + stage1_<model>.json
BEST_CTX=$(python3 - "$MODEL" <<'PY'
import json, glob, sys
model = sys.argv[1]
best = None
for p in sorted(glob.glob("experiment/stage1_*.json")) + sorted(glob.glob("experiment/stage2_*.json")):
    try:
        d = json.load(open(p)); r = d["runs"][0]
        if r.get("model") != model: continue
        s = r["summary"]
        cand = (s["correct"], -r.get("ram_bytes_max", s.get("ram_bytes_max", 0)))
        if best is None or cand > best[0]:
            best = (cand, r.get("num_ctx"))
    except Exception:
        pass
print(best[1] if best else 8192)
PY
)
[ -z "$BEST_CTX" ] && BEST_CTX=8192
echo "=== BEST CTX: $BEST_CTX ==="

# Этап 3: промпты compact/strict (default уже есть)
for p in compact strict; do
  echo "=== STAGE3 prompt=$p ctx=$BEST_CTX model=$MODEL ==="
  post "{\"limit\":10,\"budgets\":[12000],\"model\":\"$MODEL\",\"num_ctx\":$BEST_CTX,\"prompt\":\"$p\",\"validator\":\"deepseek-flash\"}" \
    "experiment/stage3_${p}.json"
done

echo "=== BEST PROMPT (сводка stage3) ==="
python3 - "$MODEL" "$BEST_CTX" <<'PY'
import json, glob, sys
model, ctx = sys.argv[1], int(sys.argv[2])
best = None
for p in sorted(glob.glob("experiment/stage3_*.json")):
    try:
        d = json.load(open(p)); r = d["runs"][0]
        if r.get("prompt") == "" : name = "default"
        else: name = r.get("prompt")
        if r.get("model") != model or r.get("num_ctx") != ctx: continue
        s = r["summary"]
        cand = (s["correct"], -s["time_ms"])
        if best is None or cand > best[0]:
            best = (cand, name)
    except Exception:
        pass
print(best[1] if best else "default")
PY

echo "=== СВОДНАЯ ТАБЛИЦА ==="
python3 experiment/summarize.py

echo STAGES_DONE
