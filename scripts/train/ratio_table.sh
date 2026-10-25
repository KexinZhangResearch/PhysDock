#!/usr/bin/env bash
# The ratio sweep (scripts/train/ratio_sweep.sh) as a table: one row per run (logs/train/ratio_*), sorted by the x_mse of the last logged step; the head (0e:0o:1o:1e),
# the share of scalars, the parameters, the current step, x_mse / slddt (mean of the last 5 log lines, smoother than one) and the validation (val loss, lrmsd).
#   sh scripts/train/ratio_table.sh                 (once)
#   watch -n 60 sh scripts/train/ratio_table.sh     (refreshed every minute)
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT/logs/train" || exit 1
printf "%-16s %-14s %7s %6s %7s %9s %9s %8s %8s  %s\n" run head scalars params step x_mse slddt val_loss lrmsd status
for d in ratio_*/; do
  n=${d%/}
  f=$n/train.log
  [ -f "$f" ] || continue
  head=$(python3 -c "import json; h = json.load(open('.ratio_runs.json'))['$n']['head']; print(':'.join(str(h[k]) for k in ('0e', '0o', '1o', '1e')))" 2>/dev/null)
  scal=$(python3 -c "import json; h = json.load(open('.ratio_runs.json'))['$n']['head']; w = h['0e'] + h['0o'] + 3 * h['1o'] + 3 * h['1e']; print(f\"{100 * (h['0e'] + h['0o']) / w:.0f}%\")" 2>/dev/null)
  params=$(grep -ao 'Pomelo: [0-9.]*M' "$f" | head -1 | cut -d' ' -f2)
  last5=$(grep -ao 'step [0-9]* x_mse [0-9.]* slddt [0-9.]*' "$f" | tail -5)
  step=$(echo "$last5" | tail -1 | awk '{print $2}')
  xm=$(echo "$last5" | awk 'NF {s += $4; n++} END {if (n) printf "%.4f", s / n}')
  sl=$(echo "$last5" | awk 'NF {s += $6; n++} END {if (n) printf "%.4f", s / n}')
  val=$(grep -ao 'val/loss=[0-9.]*, val/lrmsd=[0-9.]*' "$f" | tail -1)
  vl=$(echo "$val" | sed -n 's/.*val\/loss=\([0-9.]*\).*/\1/p')
  lr=$(echo "$val" | sed -n 's/.*val\/lrmsd=\([0-9.]*\).*/\1/p')
  status=running
  grep -qa 'max_steps=.* reached' "$f" && status=done
  grep -qa 'Error executing\|OutOfMemory' "$f" && status=CRASHED
  [ -z "$step" ] && [ "$status" = running ] && status=starting
  printf "%-16s %-14s %7s %6s %7s %9s %9s %8s %8s  %s\n" "$n" "${head:--}" "${scal:--}" "${params:--}" "${step:--}" "${xm:--}" "${sl:--}" "${vl:--}" "${lr:--}" "$status"
done | sort -k6,6g
