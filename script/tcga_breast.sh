#!/bin/bash

# Requires the cvxbiclustr package (pip install .); its CLI replaces cvxclustr.py.
BIN_PROGRAM=cvxbiclustr
data_path=$(cd "$(dirname "$0")/../data" && pwd)
out_path=${OUT_DIR:-${TMPDIR:-/tmp}}
nrun=5

# w/ compression
for i in $(seq 1 $nrun)
do
  echo "compressed: $i"

  ${BIN_PROGRAM} \
    --gamma 1,10,100,1000,5000,10000 \
    --col_knn 5 \
    --row_knn 3 \
    --tol 0.001 \
    --max_iter 10000 \
    --output ${out_path}/result.json \
    --data ${data_path}/tcga_breast.csv \
    --verbose 1
done

# w/o compression
gamma_list=("1" "10" "100" "1000" "5000" "10000")
  
for i in $(seq 1 $nrun)
do
  echo "non-compressed: $i"
  for gamma in ${gamma_list[@]}
    do
      ${BIN_PROGRAM} \
      --gamma ${gamma} \
      --col_knn 5 \
      --row_knn 3 \
      --tol 0.001 \
      --max_iter 10000 \
      --output ${out_path}/result.json \
      --data ${data_path}/tcga_breast.csv \
      --verbose 1
  done
done

exit
