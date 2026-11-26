# GPU environment for ProbAbEx on the RCI cluster. Source it on an A100 node:
#   srun -p amdgpufast --gres=gpu:a100:1 --mem=48G --time=02:00:00 --pty bash -i
#   source scripts/gpu_env.sh
#   julia --project=. experiments/search_mnist.jl
#
# Use A100 (amdgpufast) or newer. On the V100 nodes (gpufast) the cuDNN bundled with
# Reactant_jll 0.0.264 fails on the VAEAC convolutions: "No valid config found" with
# autotuning, CUDNN_STATUS_EXECUTION_FAILED without it.
# The first run on the AMD nodes re-precompiles packages for that CPU (~5 min).

# libcublasLt.so.12, which the bundled cuDNN loads at run time and Reactant does not ship
module load CUDA/12.9.1
export PATH=/mnt/appl/software/Julia/1.11.7/bin:$PATH
# keep XLA's default autotuning
unset XLA_FLAGS
