# Prints FusedVAEACSDP (one compiled kernel: sample + classify + average on the GPU) next to
# the generic SampledSDP path on a few masks. Run on an A100 node (see scripts/gpu_env.sh):
#   julia --project=. test/gpu/compare_fused_generic.jl
include(joinpath(@__DIR__, "..", "..", "experiments", "setup_mnist_vaeac.jl"))
include(joinpath(@__DIR__, "..", "regression", "common.jl"))
include(joinpath(@__DIR__, "generic_sdp.jl"))

image_idx = 62
n = N_SAMPLES
fused = sdp_criterion(image_idx; seed = nothing, fixed_seed = false)   # fresh samples per call
generic = generic_criterion(image_idx)

println("n = $n samples per estimate, predicted label = $(predicted(image_idx)), dataset label = $(y_train[image_idx])")
println(rpad("|mask|", 8), rpad("Q fused", 10), rpad("Q fused again", 15), rpad("Q generic", 11), rpad("diff", 9), "4σ")
ok = true
for m in probe_masks(784)
    q1 = PAE.sdp(fused, m)
    q1b = PAE.sdp(fused, m)
    q2 = PAE.sdp(generic, m)
    tol = mc_tol(q1, q2, n)
    global ok &= abs(q1 - q2) ≤ tol
    println(rpad(length(m), 8), rpad(round(q1, digits = 4), 10), rpad(round(q1b, digits = 4), 15),
            rpad(round(q2, digits = 4), 11), rpad(round(q1 - q2, digits = 4), 9), round(tol, digits = 4))
end
println(ok ? "PASS: fused and generic agree within MC noise" : "FAIL: difference larger than 4σ")
