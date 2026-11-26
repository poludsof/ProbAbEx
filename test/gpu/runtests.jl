# GPU tests of FusedVAEACSDP. Run on an A100 node (see scripts/gpu_env.sh):
#   PAE_N_SAMPLES=500 julia --project=. test/gpu/runtests.jl
using Test
include(joinpath(@__DIR__, "..", "..", "experiments", "setup_mnist_vaeac.jl"))
include(joinpath(@__DIR__, "..", "regression", "common.jl"))
include(joinpath(@__DIR__, "generic_sdp.jl"))

n = N_SAMPLES
full = PAE.full_mask(784)

@testset "FusedVAEACSDP (n = $n)" begin
    @testset "full mask: Q = 1 iff the classifier predicts the label (one image per label)" begin
        images = [findfirst(==(label), y_train) for label in 1:10]
        predicted = [argmax(vec(cpu_cls(X_train[:, i]))) for i in images]
        for (i, p) in zip(images, predicted)
            q = PAE.sdp(sdp_criterion(i), full)
            println("image $i: label $(y_train[i]), CNN predicts $p, Q(full mask) = $q")
            @test q == (p == y_train[i] ? 1.0 : 0.0)
        end
        @test count(predicted .== y_train[images]) ≥ 8   # the check above is not vacuous
    end

    @testset "fused vs generic within 4σ" begin
        for image_idx in (62, findfirst(==(1), y_train)), m in probe_masks(784)
            q1 = PAE.sdp(sdp_criterion(image_idx), m)
            q2 = PAE.sdp(generic_criterion(image_idx), m)
            println("image $image_idx, |mask| = $(length(m)): fused $q1, generic $q2")
            @test abs(q1 - q2) ≤ mc_tol(q1, q2, n)
        end
    end

    @testset "fresh samples per call unless the seed is fixed" begin
        # masks whose SDP is strictly between 0 and 1, so repeated estimates can differ
        masks = [m for m in probe_masks(784) if 0.05 < PAE.sdp(generic_criterion(62), m) < 0.95]
        @test !isempty(masks)

        c = sdp_criterion(62)
        @test any(PAE.sdp(c, m) != PAE.sdp(c, m) for m in masks)

        c = sdp_criterion(62; seed = 1, fixed_seed = true)
        @test all(PAE.sdp(c, m) == PAE.sdp(c, m) for m in masks)
        c2 = sdp_criterion(62; seed = 1, fixed_seed = true)
        @test all(PAE.sdp(c, m) == PAE.sdp(c2, m) for m in masks)
        c3 = sdp_criterion(62; seed = 2, fixed_seed = true)
        @test any(PAE.sdp(c, m) != PAE.sdp(c3, m) for m in masks)

        # the same seed without fixing it: same first draw, then it advances
        a, b = sdp_criterion(62; seed = 5), sdp_criterion(62; seed = 5)
        m = first(masks)
        @test PAE.sdp(a, m) == PAE.sdp(b, m)
        @test_throws ArgumentError sdp_criterion(62; fixed_seed = true)
    end
end
