# Shared setup for the MNIST experiments: the CNN, the VAEAC sampler and the fused SDP kernel
# on the GPU. Included by search_mnist.jl and run_experiments.jl. Run on a GPU node:
#   srun -p gpufast --gres=gpu:1 --mem=16000 --pty bash -i
import ProbAbEx as PAE
using ProbAbEx: ExplanationProblem, ForwardSearch, BackwardSearch, Lookahead, search
using Lux, MLDatasets, Random, Reactant, TimerOutputs   # Lux provides reactant_device

const MODELS = joinpath(@__DIR__, "..", "models")

Reactant.set_default_backend("gpu")
dev = reactant_device(; force = true)

cls = PAE.load_classifier(joinpath(MODELS, "mnist_conv_model.jls"), dev)
sampler = PAE.load_vaeac_sampler(joinpath(MODELS, "small_new_vaeac.jls"), dev)

# number of samples per SDP estimate, evaluated in batches of `batch_size`;
# the kernel does not depend on the image, so it is compiled once and shared
const N_SAMPLES = 10_000
const BATCH_SIZE = 1000
kernel = PAE.build_compiled_accuracy_looped(sampler, cls.model, cls.ps, cls.st, dev, N_SAMPLES, BATCH_SIZE)

# MNIST binarized to {0,1}; labels 1..10
X_train, y_train = let (X, y) = MNIST(split = :train)[:]
    Float32.(PAE.preprocess_binary(X)), y .+ 1
end

sdp_criterion(image_idx) = PAE.FusedVAEACSDP(kernel, sampler, cls, X_train[:, image_idx], y_train[image_idx])
