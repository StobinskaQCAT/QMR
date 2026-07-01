#!/bin/bash

# Specify parameters of the run or put them into the loop
NUM_OF_MODES=3
CUTOFF=2
INTERFEROMETERS_EPSILON=0.0
AVERAGES_LENGTH=4
UPDATE_RULE=5
ENC=1

EXP="second_order"
DATA_LENGTH=1000
SPLIT_RATIO=0.6
DATA_LAG=10
WARMUP_TIME=20

MULTIPLEXING=1
RUN_NUM=1

PREP_PARAMS=(0 0)
TOMO_PARAMS=(0 0)

# go to one directory above the script directory i.e. QMEM
# https://stackoverflow.com/questions/59895/how-do-i-get-the-directory-where-a-bash-script-is-located-from-within-the-script
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)

cd "$SCRIPT_DIR"/.. || exit

mkdir -p figs
mkdir -p results

cd "./QMEM" || exit

#for PREP_PARAMS_1 in 0 0.2 0.4 0.6 0.8 1 1.2 1.4 1.6; do
#  for PREP_PARAMS_2 in 0 0.2 0.4 0.6 0.8 1 1.2 1.4 1.6; do

#    PREP_PARAMS[0]=$PREP_PARAMS_1
#    PREP_PARAMS[1]=$PREP_PARAMS_2

for AVERAGES_LENGTH in 4; do

  # Run the program with the specified parameters and including quantum module
  python3 -m main \
    --num_of_modes=$NUM_OF_MODES \
    --cutoff=$CUTOFF \
    --interferometers_epsilon=$INTERFEROMETERS_EPSILON \
    --averages_length=$AVERAGES_LENGTH \
    --update_rule=$UPDATE_RULE \
    --enc=$ENC \
    --exp=$EXP \
    --data_length=$DATA_LENGTH \
    --split_ratio=$SPLIT_RATIO \
    --data_lag=$DATA_LAG \
    --warmup_time=$WARMUP_TIME \
    --multiplexing=$MULTIPLEXING \
    --run_num=$RUN_NUM \
    --prep_params ${PREP_PARAMS[0]} ${PREP_PARAMS[1]} \
    --tomo_params ${TOMO_PARAMS[0]} ${TOMO_PARAMS[1]}

  #  done
done
