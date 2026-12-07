#!/bin/bash
# job.sh <src: new|old> <w> <h> <seed>
S=/tmp/claude-0/-home-user-MapGener/23310dff-d18c-5271-bddc-9fbae3326f36/scratchpad
src=$1; w=$2; h=$3; seed=$4
case $src in new) SRC=$S/src128/src;; old) SRC=$S/src127/src;; esac
out=$S/ens/res/${src}_${w}x${h}_${seed}.json
[ -f "$out" ] && exit 0
cd $S/ens && HEXWORLD_PMGE_LIBRARY=/home/user/MapGener/pmge/build/libpmge.so timeout 5400 $S/venv/bin/python -I -c "import sys; sys.path.insert(0,'$SRC'); sys.argv=['x','$w','$h','$seed','$out']; exec(open('$S/ens/run_one.py').read())" 2>&1 | grep -v Warning | grep -v nanmin | tail -2
