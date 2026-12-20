set -euo pipefail
first=$1;second=$2;block=$3
launch() {
 local arm=$1 pair=$2 src
 case "$arm" in
 pr) src=$PR_TREE;;
 port) src=$PORT_TREE;;
 async|packed) src=$FLASH_TREE;;
 esac
 for i in {1..80};do
   if [[ -z "$(nvidia-smi -i "$pair" --query-compute-apps=pid --format=csv,noheader)" ]];then break;fi
   sleep 5
 done
 test -z "$(nvidia-smi -i "$pair" --query-compute-apps=pid --format=csv,noheader)"
 CUDA_VISIBLE_DEVICES="$pair" PYTHONPATH="$src${EXTRA_PATH:+:$EXTRA_PATH}" python -u serve.py "$arm" "$block"
}
launch "$first" 0,1 & a=$!
launch "$second" 2,3 & b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
exit "$rc"
