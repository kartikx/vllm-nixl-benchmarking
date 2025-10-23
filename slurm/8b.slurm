#!/bin/bash
#SBATCH --job-name="xpyd benchmark 8b"
#SBATCH --output="./results/slurm-temp-%j.out"
#SBATCH --error="./results/slurm-temp-%j.err"
#SBATCH --partition=gpuA100x4,gpuA100x4-interactive
#SBATCH --mem=80G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=closest
#SBATCH --account=bcjw-delta-gpu
#SBATCH -t 00:59:59

# Ensure results directory exists for SLURM logs
mkdir -p ./results

# module reset
module load cuda/12.4

# setup
# Change this to the environment you want to use.
source $nvme_dir/uv/vllm-source/bin/activate

export UCX_HOME=$HOME/ucx
export UCX_TLS=cuda_ipc,cuda_copy,sm,self,tcp
export UCX_NET_DEVICES=lo

export LD_LIBRARY_PATH=$UCX_HOME/lib:/sw/external/python/anaconda3/lib:$LD_LIBRARY_PATH
export PATH=$UCX_HOME/bin:$PATH
# export UCX_PROTO_INFO=y
# export UCX_LOG_LEVEL=debug
export PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus_multiproc_dir
mkdir -p $PROMETHEUS_MULTIPROC_DIR

# srun nvidia-smi topo -m

## Allow overriding which benchmark script to run
export BENCH_SCRIPT="./benchmark_xpyd.sh"

export MODELS="${MODELS:-meta-llama/Llama-3.1-8B}"
export RESULT_DIR="${RESULT_DIR:-./results}"
export PD_RATIO_LIST="${PD_RATIO_LIST:-1,1 2,1 3,1 1,2 1,3 2,2}"
export INPUT_OUTPUT_LIST="${INPUT_OUTPUT_LIST:-1000:100}"
export NUM_PROMPTS_LIST="${NUM_PROMPTS_LIST:-500}"
export RPS_LIST="${RPS_LIST:-20}"
export TORCH_PROFILE="${TORCH_PROFILE:-false}"
export VLLM_DIR="${VLLM_DIR:-/u/kramesh/Code/vllm}"
export EAGER_EXECUTION="${EAGER_EXECUTION:-false}"

# Pass SLURM job ID to the benchmark script for unified logging
export SLURM_JOBID

# TODO slurm logs should also go in the results folder.

## Echo the key runtime variables so they're visible in the job log
echo -e "job $SLURM_JOBID is starting on `hostname`\n\n"
echo "MODELS=$MODELS"
echo "RESULT_DIR=$RESULT_DIR"
echo "PD_RATIO_LIST=$PD_RATIO_LIST"
echo "INPUT_OUTPUT_LIST=$INPUT_OUTPUT_LIST"
echo "NUM_PROMPTS_LIST=$NUM_PROMPTS_LIST"
echo "RPS_LIST=$RPS_LIST"
echo "TORCH_PROFILE=$TORCH_PROFILE"
echo "VLLM_DIR=$VLLM_DIR"
echo "EAGER_EXECUTION=$EAGER_EXECUTION"

srun bash ./benchmark_xpyd.sh