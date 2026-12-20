#!/bin/bash
set -eu
umask 077
d=final9
run(){
 tag=$1
 if [[ -f $d/$tag.rc ]];then return 0;fi
 echo "START $tag $(date -Is)"
 result=0
 python3 -u "$d/guard.py" "$d/$tag" "$d/job.sh" "$@" > "$d/$tag.log" 2>&1 || result=$?
 echo "$result" > "$d/$tag.rc"
 echo "END $tag rc=$result $(date -Is)"
}
exec 7>final9/queue.lock
flock -n 7
run ci_candidate_full
run ci_base_full
for i in {1..720};do if [[ -f $d/ready ]];then break;fi;sleep 5;done
test -f $d/ready
source "$d/plan.sh"
