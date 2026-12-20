aux(){
 local step=$1;shift
 local status=0
 (cd final9 && "$@") >"final9/$step.log" 2>&1 || status=$?
 echo "$status" >"final9/$step.rc"
 echo "CHECK $step rc=$status $(date -Is)"
}
py=../buildenv/bin/python
run base_stable base 1 0
run p28_stable p28 1 0
run fault_stable p28 1 1
run fault128_stable p28 1 1
run base_native base 0 0
run p28_native p28 0 0
aux compare "$py" compare9.py
aux forced "$py" forced9.py
for suite in candidate_engram base_engram base_aux candidate_aux;do run "ci_$suite";done
for suite in base_full candidate_full base_aux candidate_aux base_engram candidate_engram; do
 if [[ $(cat "final9/ci_$suite.rc") != 0 ]];then run "ci_${suite}_repeat";fi
done
aux classify "$py" classify.py
for block in r1 r2;do
 arms="A Bdirect C P F"
 if [[ $block == r2 ]]; then arms="F P C Bdirect A";fi
 for arm in $arms;do
  for kind in short long;do
   label=${block}_${kind}_${arm}
   run "serve_$label" "$kind" "$label" "$arm" 5
  done
 done
done
aux audit "$py" audit9.py
aux perf "$py" perf9.py
aux cleanup "$py" cleanup9.py
aux finish "$py" finish9.py
echo "QUEUE_FINISHED $(date -Is)"
