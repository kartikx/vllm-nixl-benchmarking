#!/bin/bash
#SBATCH --job-name="xpyd benchmark 8b"
#SBATCH --output="./logs/xpyd-benchmark-8b-main-%j.out"
#SBATCH --error="./logs/xpyd-benchmark-8b-main-%j.err"
#SBATCH --partition=gpuA100x4,gpuA100x4-interactive
#SBATCH --mem=80G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=2
#SBATCH --gpu-bind=closest
#SBATCH --account=bcjw-delta-gpu
#SBATCH -t 00:10:00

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
export UCX_PROTO_INFO=y
# export UCX_LOG_LEVEL=debug
export PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus_multiproc_dir
mkdir -p $PROMETHEUS_MULTIPROC_DIR

# srun nvidia-smi topo -m

## Allow overriding which benchmark script to run
export BENCH_SCRIPT="./benchmark_xpyd.sh"

export MODELS="${MODELS:-meta-llama/Llama-3.1-8B}"
export RESULT_DIR="${RESULT_DIR:-./results/8B}"
export PD_RATIO_LIST="${PD_RATIO_LIST:-1,1 2,1 3,1 1,2 1,3 2,2}"
export INPUT_OUTPUT_LIST="${INPUT_OUTPUT_LIST:-1000,100}"
export NUM_PROMPTS_LIST="${NUM_PROMPTS_LIST:-500}"
export RPS_LIST="${RPS_LIST:-20}"
export TORCH_PROFILE="${TORCH_PROFILE:-false}"
export TORCH_PROFILER_DIR="${TORCH_PROFILER_DIR:-/u/kramesh/Code/vllm-nixl-testing/profile}"
export VLLM_DIR="${VLLM_DIR:-/u/kramesh/Code/vllm}"

if [ "$TORCH_PROFILE" = "true" ]; then
    mkdir -p $TORCH_PROFILER_DIR
fi

## Echo the key runtime variables so they're visible in the job log
echo -e "job $SLURM_JOBID is starting on `hostname`\n\n"
echo "MODELS=$MODELS"
echo "RESULT_DIR=$RESULT_DIR"
echo "PD_RATIO_LIST=$PD_RATIO_LIST"
echo "INPUT_OUTPUT_LIST=$INPUT_OUTPUT_LIST"
echo "NUM_PROMPTS_LIST=$NUM_PROMPTS_LIST"
echo "RPS_LIST=$RPS_LIST"
echo "TORCH_PROFILE=$TORCH_PROFILE"
echo "TORCH_PROFILER_DIR=$TORCH_PROFILER_DIR"
echo "VLLM_DIR=$VLLM_DIR"

srun bash ./benchmark_xpyd.sh