#!/bin/bash

# Requires the cvxbiclustr package (pip install .); its CLI replaces cvxclustr.py.
BIN_PROGRAM=cvxbiclustr
data_path=$(cd "$(dirname "$0")/../data" && pwd)
out_path=${OUT_DIR:-${TMPDIR:-/tmp}}
nrun=5

# run with different threads
nthread_list=("1" "4" "8" "16")
  

for nthread in ${nthread_list[@]}
do
  echo "nthread: $nthread"
  
  for i in $(seq 1 $nrun)
  do
      echo "nrun: $i"
      ${BIN_PROGRAM} \
      --gamma 100 \
      --col_knn 20 \
      --row_knn 20 \
      --tol 0.001 \
      --max_iter 10000 \
      --nthreads $nthread \
      --output ${out_path}/result.json \
      --data ${data_path}/tcga_breast.csv \
      --verbose 1
  done
done

exit
