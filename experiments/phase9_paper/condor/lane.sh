#!/bin/bash
# HTCondor job: run ONE stage of run_paper_exps.sh on one GPU, in the cmsml container.
# W (set in stage.sub) is the working area on /shared: repo clone, Python packages, live logs.
# Everything this job writes goes under $W (plus the container's /tmp).
set -u
stage=${1:?usage: lane.sh <stage>}
export PYTHONUSERBASE=$W/pyuser                    # packages installed by setup (pip --user)
export PATH=$PYTHONUSERBASE/bin:$PATH
for d in "$PYTHONUSERBASE"/lib/python3*/site-packages; do   # also if the image disables user site
  [ -d "$d" ] && export PYTHONPATH=$d${PYTHONPATH:+:$PYTHONPATH}
done
export PY=python3                                  # the cmsml image may have no "python"
mkdir -p "$W/joblogs"
log=$W/joblogs/$stage.log
echo "### $(date '+%F %T') start on $(hostname): $stage" >> "$log"
bash "$W/LorentzParT-JEPA/experiments/phase9_paper/run_paper_exps.sh" "$stage" >> "$log" 2>&1
rc=$?
echo "### $(date '+%F %T') exit $rc" >> "$log"
echo "$stage exit $rc" > status.txt                # the only file sent back through the queue
exit $rc
