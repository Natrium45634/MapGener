#!/bin/bash
# A4 matrix, BENCHMARK_PLAN 15.3; one process at a time
cd /home/user/MapGener
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HEXWORLD_PMGE_LIBRARY=/home/user/MapGener/pmge/build/libpmge.so
PY=$SCRATCH/venv/bin/python
T0=$(date +%s)
check() {  # HARD gate H2 + status; stop the queue on failure
  $PY - "$1" <<'PYEOF' || { echo "STOP_HARD $1"; exit 3; }
import json, sys
j = json.load(open(sys.argv[1] + "/run.json"))
r = j["ledger"].get("relative_residual")
assert r is not None and r <= 1e-9, ("ledger", r)
assert j["status"] != "CONVERGED" or j["init"] == "legacy", j["status"]
PYEOF
}
one() {  # world store init rep
  d=$SCRATCH/a4/matrix/$1_$3_r$4
  rem=$(( 3600 - ($(date +%s) - T0) ))
  [ $rem -gt 0 ] || { echo "BUDGET_EXHAUSTED before $d"; exit 4; }
  timeout $rem $PY tools/cryo2/ref_run.py $d --world $1 --store $2 --init $3 --inputs-cache $SCRATCH/a4/matrix/$1_inputs.pkl > $d.log 2>&1; rc=$?
  [ $rc -eq 124 ] && { echo "BUDGET_EXHAUSTED_INCOMPLETE $d"; exit 4; }
  [ $rc -eq 0 ] || { echo "FAIL $d"; tail -3 $d.log; exit 2; }
  check $d
  echo "DONE $1 $3 r$4 $(tail -1 $d.log | cut -c1-120) elapsed=$(( $(date +%s) - T0 ))s"
}
B01=$SCRATCH/perf2/bench/B01/store; B05=$SCRATCH/perf2/bench/B05/store; B03=$SCRATCH/perf2/bankstore
for r in 1 2 3; do for i in legacy d0_is auto; do one B01 $B01 $i $r; done; done
echo "B01_DONE elapsed=$(( $(date +%s) - T0 ))s"
for i in legacy d0_is auto; do one B05 $B05 $i 1; done
echo "B05_DONE elapsed=$(( $(date +%s) - T0 ))s"
one B03 $B03 auto 1
el=$(( $(date +%s) - T0 ))
echo "B03_AUTO_DONE elapsed=${el}s"
if [ $el -le 2700 ]; then one B03 $B03 d0_is 1; else echo "B03_LIS_SKIPPED_BUDGET elapsed=${el}s"; fi
echo "QUEUE_DONE elapsed=$(( $(date +%s) - T0 ))s"
