#!/usr/bin/env bash
# End-to-end reproduction: results -> figures -> PDF -> audit.
#
#   bash scripts/run_all.sh                                # synthetic (CPU-friendly)
#   SOURCE=hemg ROOT=/data/faces bash scripts/run_all.sh   # real corpus
#
# Env: EPOCHS, N, SIZE, SOURCE, ROOT, REQUIRE_REAL, MIN_SAMPLES
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PYTHONPATH"

EPOCHS=${EPOCHS:-5}
N=${N:-512}
SIZE=${SIZE:-64}
SOURCE=${SOURCE:-synthetic}
ROOT=${ROOT:-}
# Sweep per model so the mixer comparison is not confounded by a shared lr:
# at 1e-3 the CNN converges while the fusion/Mamba stacks diverge.
LRS=${LRS:-1e-3 3e-4 1e-4}

SRC_ARGS=(--source "$SOURCE")
[ -n "$ROOT" ] && SRC_ARGS+=(--root "$ROOT")

echo "[1/6] Encryption forensics report"
python -m encryption_forensics.run_analysis

echo "[2/6] Full model x task benchmark grid -> results/summary.csv"
python -m experiments.benchmark --epochs "$EPOCHS" --n "$N" --size "$SIZE" \
    --lrs $LRS "${SRC_ARGS[@]}"

echo "[3/6] Robustness sweep (fusion / deepfake) -> results/robustness.json"
ROOT="$ROOT" SOURCE="$SOURCE" EPOCHS="$EPOCHS" N="$N" SIZE="$SIZE" python - <<'PY'
import csv, json, os
from deepfake_detection.pipeline import run_deepfake
root = os.environ.get("ROOT") or None

# Reuse the lr the grid selected for deepfake/fusion. Retraining at the 1e-3
# default would diverge and make the whole sweep single-class.
lr = 1e-3
try:
    with open("results/summary.csv") as f:
        for r in csv.DictReader(f):
            if r.get("task") == "deepfake" and r.get("model") == "fusion":
                lr = float(r["lr"]); break
except (OSError, KeyError, ValueError):
    pass
print(f"robustness sweep: fusion @ lr={lr:g}")

res = run_deepfake(epochs=int(os.environ["EPOCHS"]), n=int(os.environ["N"]),
                   size=int(os.environ["SIZE"]), lr=lr,
                   source=os.environ["SOURCE"], root=root)
os.makedirs("results", exist_ok=True)
with open("results/robustness.json", "w") as f:
    json.dump(res["robustness"], f, indent=2)
print(json.dumps(res["robustness"], indent=2))
PY

echo "[4/6] Figures -> figures/  (and sync into paper/figures/)"
python scripts/make_figures.py
mkdir -p paper/figures
for f in figures/*.png figures/*.pdf; do
    [ -e "$f" ] && cp -f "$f" "paper/figures/$(basename "$f")"
done

echo "[5/6] Build PDF -> paper/main.pdf"
( cd paper && pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null 2>&1 \
  && (bibtex main >/dev/null 2>&1 || true) \
  && pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null 2>&1 \
  && pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null 2>&1 ) \
  || { echo "  pdflatex FAILED — see paper/main.log"; exit 1; }
echo "  paper/main.pdf"

echo "[6/6] Audit"
AUDIT_ARGS=(--skip-reproduce --json results/audit_report.json)
[ "${REQUIRE_REAL:-0}" = "1" ] && AUDIT_ARGS+=(--require-real)
[ -n "${MIN_SAMPLES:-}" ] && AUDIT_ARGS+=(--min-samples "$MIN_SAMPLES")
python scripts/audit.py "${AUDIT_ARGS[@]}"

echo "Done. See results/, figures/, paper/main.pdf, results/audit_report.json"
