#!/bin/bash
# usage: bench_mcm.sh <mcm-binary> <level-flag> <file>
BIN=$1; LVL=$2; F=$3
W=$(mktemp -d ${TMPDIR:-/tmp}/mcmbench.w.XXXX)
mkdir $W/c $W/d
cp "$F" $W/c/in.json
cd $W/c
t0=$(date +%s.%N); $BIN $LVL in.json ../in.mcm >/dev/null 2>&1; t1=$(date +%s.%N)
cd $W/d; $BIN d ../in.mcm >/dev/null 2>&1; t2=$(date +%s.%N)
sz=$(stat -c %s $W/in.mcm); orig=$(stat -c %s $W/c/in.json)
ok=$(cmp -s $W/d/in.json $W/c/in.json && echo OK || echo FAIL)
printf "%-20s %s orig=%d comp=%d ctime=%.3f dtime=%.3f dMB/s=%.2f %s\n" $(basename $F) $LVL $orig $sz $(echo "$t1-$t0"|bc) $(echo "$t2-$t1"|bc) $(echo "$orig/($t2-$t1)/1000000"|bc -l) $ok
cd /; rm -rf $W
