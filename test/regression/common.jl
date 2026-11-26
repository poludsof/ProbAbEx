# Shared setup for the regression baseline (record_*.jl) and its comparison (compare_*.jl).
# Everything here must work with both the old and the refactored code, so it only uses
# Base, StaticBitSets, Lux and plain data.

using Random, Serialization, StaticBitSets, Statistics, Lux, MLDatasets

const REG_DIR = @__DIR__
const ROOT = normpath(joinpath(REG_DIR, "..", ".."))
const BASELINE_CPU = joinpath(REG_DIR, "baseline_cpu.jls")
const BASELINE_GPU = joinpath(REG_DIR, "baseline_gpu.jls")

ENV["DATADEPS_ALWAYS_ACCEPT"] = "true"

mask_from(n, ii) = foldl(push, ii; init = SBitSet{cld(n, 64), UInt64}())

# MNIST binarized to {0,1}, exactly as tests/vaeac_search.jl does it
function mnist_binary(idx)
    X, y = MNIST(split = :train)[:]
    xb = Float32.(reshape(Float32.(X) .>= 0.5, 28 * 28, :))
    xb[:, idx], y[idx] + 1
end

# The trained CNN on the CPU, as a plain function on flat 784×n inputs
function cpu_cnn()
    model, ps, st = deserialize(joinpath(ROOT, "models", "mnist_conv_model.jls"))
    st = Lux.testmode(st)
    (model, ps, st), x -> first(model(reshape(x, 28, 28, 1, :), ps, st))
end

# Deterministic toy criterion for search tests: accuracy grows with the summed weight of
# the selected features and is quantized to 0.05 to create ties (tie-breaking must match).
function toy_acc(n; seed = 1)
    w = rand(MersenneTwister(seed), n)
    w ./= sum(w) / 1.3
    ii -> round(min(1.0, sum((w[i] for i in ii); init = 0.0)) / 0.05) * 0.05
end

# Masks used for the criterion-level comparison
function probe_masks(n; seed = 7)
    rng = MersenneTwister(seed)
    [mask_from(n, Int[]), mask_from(n, 1:n), [mask_from(n, randperm(rng, n)[1:k]) for k in (5, 50, 200, 400)]...]
end
