#!/usr/bin/env bash
# Local launcher: packs the code, rents a Colab GPU (default A100), runs run_bonus.py in the background on the VM
# (a single long `colab exec` hits the CLI's 120 s HTTP read timeout), polls its log, downloads bonus/results/oasis.
# Usage (project root):  bash scripts/colab/launch_bonus.sh [A100|L4|T4]
set -e
GPU=${1:-A100}
S=bonus-oasis
tar czf /tmp/code.tgz scripts TransMorph_repo requirements.txt
colab new -s $S --gpu $GPU
colab upload -s $S /tmp/code.tgz /content/code.tgz
colab upload -s $S scripts/colab/run_bonus.py /content/run_bonus.py
echo 'import subprocess; subprocess.Popen("nohup python /content/run_bonus.py > /content/run.log 2>&1 &", shell=True)' | colab exec -s $S
while true; do
  sleep 60
  echo 'import subprocess; print(subprocess.run("tail -n 3 /content/run.log", shell=True, capture_output=True, text=True).stdout)' | colab exec -s $S | tail -n 4
  echo 'import subprocess; print(subprocess.run("tail -n 1 /content/run.log", shell=True, capture_output=True, text=True).stdout)' | colab exec -s $S | grep -qE '^(DONE|Traceback|.*Error)' && break
done
colab download -s $S /content/run.log bonus_run.log || true
colab download -s $S /content/bonus_results.tgz bonus_results.tgz
colab stop -s $S
tar xzf bonus_results.tgz && rm bonus_results.tgz
echo "Results in bonus/results/oasis/"
