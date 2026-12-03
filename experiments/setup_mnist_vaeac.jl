# Shared setup for the MNIST experiments: the CNN, the VAEAC sampler and the fused SDP kernels
# on the GPU. Included by search_mnist.jl and run_experiments.jl. Run on an A100 node
# (see scripts/gpu_env.sh).
import ProbAbEx as PAE
using ProbAbEx: ExplanationProblem, ForwardSearch, BackwardSearch, Lookahead, search
using Lux, MLDatasets, Random, Reactant, TimerOutputs   # Lux provides reactant_device

const MODELS = joinpath(@__DIR__, "..", "models")

# PAE_BACKEND=cpu runs everything on Reactant's CPU backend (slow; for quick checks)
Reactant.set_default_backend(get(ENV, "PAE_BACKEND", "gpu"))
dev = reactant_device(; force = true)

cls = PAE.load_classifier(joinpath(MODELS, "mnist_conv_model.jls"), dev)
cls_cpu = PAE.load_classifier(joinpath(MODELS, "mnist_conv_model.jls"))
sampler = PAE.load_vaeac_sampler(joinpath(MODELS, "small_new_vaeac.jls"), dev)

# Samples per SDP estimate during the search, evaluated in batches of BATCH_SIZE, and for
# the final re-estimate of the result (environment variables PAE_N_SAMPLES /
# PAE_BATCH_SIZE / PAE_VERIFY_SAMPLES). The kernels do not depend on the image, so they
# are compiled once and shared.
const N_SAMPLES = parse(Int, get(ENV, "PAE_N_SAMPLES", "10000"))
const BATCH_SIZE = parse(Int, get(ENV, "PAE_BATCH_SIZE", string(min(1000, N_SAMPLES))))
const VERIFY_SAMPLES = parse(Int, get(ENV, "PAE_VERIFY_SAMPLES", "10000"))
kernel = PAE.build_compiled_accuracy_looped(sampler, cls.model, cls.ps, cls.st, dev, N_SAMPLES, BATCH_SIZE)
verify_kernel = PAE.build_compiled_accuracy_looped(sampler, cls.model, cls.ps, cls.st, dev,
                                                   VERIFY_SAMPLES, min(1000, VERIFY_SAMPLES))

# MNIST binarized to {0,1}; labels 1..10
X_train, y_train = let (X, y) = MNIST(split = :train)[:]
    Float32.(PAE.preprocess_binary(X)), y .+ 1
end
X_test, y_test = let (X, y) = MNIST(split = :test)[:]
    Float32.(PAE.preprocess_binary(X)), y .+ 1
end

# An explanation is about the network's own decision: y is the CNN's prediction on the
# image, not the dataset label.
predicted(image_idx) = PAE.predicted_label(cls_cpu, X_train[:, image_idx])

"""
    sdp_criterion(image_idx; seed = 1, fixed_seed = true)

The SDP criterion used during the search. By default every evaluation reuses the samples
of `seed` (common random numbers), so R is a deterministic function of the mask.
"""
sdp_criterion(image_idx; seed = 1, fixed_seed = true) =
    vaeac_criterion(X_train[:, image_idx], predicted(image_idx); seed, fixed_seed)
vaeac_criterion(x, y; seed = 1, fixed_seed = true) = PAE.FusedVAEACSDP(kernel, sampler, cls, x, y; seed, fixed_seed)

"""
    verify_criterion(image_idx; seed = 12345)

Fresh-sample estimate with VERIFY_SAMPLES samples and a seed different from the search's,
for `search(…; verify)`.
"""
verify_criterion(image_idx; seed = 12345) = vaeac_verify(X_train[:, image_idx], predicted(image_idx); seed)
vaeac_verify(x, y; seed = 12345) = PAE.FusedVAEACSDP(verify_kernel, sampler, cls, x, y; seed)
