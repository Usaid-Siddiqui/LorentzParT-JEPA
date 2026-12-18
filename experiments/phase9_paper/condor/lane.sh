#!/bin/bash
# HTCondor job: run one or more stages of run_paper_exps.sh, in order, on one GPU (cmsml container).
# W (set in stage.sub) is the working area on /shared: repo clone, Python packages, live logs.
# Everything this job writes goes under $W (plus the container's /tmp).
set -u
: "${1:?usage: lane.sh <stage> [stage ...]}"
name=$(echo "$*" | tr " " "+")
export PYTHONUSERBASE=$W/pyuser                    # packages installed by setup (pip --user)
export PATH=$PYTHONUSERBASE/bin:$PATH
for d in "$PYTHONUSERBASE"/lib/python3*/site-packages; do   # also if the image disables user site
  [ -d "$d" ] && export PYTHONPATH=$d${PYTHONPATH:+:$PYTHONPATH}
done
export PY=python3                                  # the cmsml image may have no "python"
mkdir -p "$W/joblogs"
log=$W/joblogs/$name.log
echo "### $(date '+%F %T') start on $(hostname): $*" >> "$log"
bash "$W/LorentzParT-JEPA/experiments/phase9_paper/run_paper_exps.sh" "$@" >> "$log" 2>&1
rc=$?
echo "### $(date '+%F %T') exit $rc" >> "$log"
echo "$name exit $rc" > status.txt                # the only file sent back through the queue
exit $rc
