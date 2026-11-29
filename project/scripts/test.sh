#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
source scripts/mpi_env.sh

N=${N:-20000000}
fail=0

echo "seq vs hybrid 1x1"
for mode in pi option; do
    s=$(./bin/seq_mc -m $mode -n $N -c | cut -d, -f7)
    h=$(run_hybrid 1 1 -m $mode -n $N -c | cut -d, -f7)
    if [ "$s" == "$h" ]; then echo "  ok   $mode $s"; else echo "  FAIL $mode seq=$s hybrid=$h"; fail=1; fi
done

echo "error within 4 se"
for cfg in "1 2" "2 1" "2 2" "3 2" "4 1"; do
    set -- $cfg
    for mode in pi option; do
        row=$(run_hybrid $1 $2 -m $mode -n $N -c)
        ok=$(echo "$row" | awk -F, '{ print (NF == 10 && $9 <= 4*$10) ? "ok  " : "FAIL" }')
        echo "  $ok $1x$2 $mode est=$(echo $row | cut -d, -f7) err=$(echo $row | cut -d, -f9) se=$(echo $row | cut -d, -f10)"
        [ "$ok" == "ok  " ] || fail=1
    done
done

echo "uneven split"
total=$(run_hybrid 3 1 -m pi -n 1000003 | grep -o 'trials=[0-9]*' | cut -d= -f2 | awk '{s+=$1} END{print s}')
if [ "$total" == "1000003" ]; then echo "  ok   $total"; else echo "  FAIL $total"; fail=1; fi

[ $fail -eq 0 ] || exit 1
