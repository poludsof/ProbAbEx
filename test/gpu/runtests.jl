# GPU tests of FusedVAEACSDP. Run on an A100 node (see scripts/gpu_env.sh):
#   PAE_N_SAMPLES=500 julia --project=. test/gpu/runtests.jl
using Test
include(joinpath(@__DIR__, "..", "..", "experiments", "setup_mnist_vaeac.jl"))
include(joinpath(@__DIR__, "..", "regression", "common.jl"))
include(joinpath(@__DIR__, "generic_sdp.jl"))

n = N_SAMPLES
full = PAE.full_mask(784)
fresh(i) = sdp_criterion(i; seed = nothing, fixed_seed = false)   # new samples on every call

@testset "FusedVAEACSDP (n = $n)" begin
    @testset "full mask gives Q = 1 for the predicted label (one image per dataset label)" begin
        # image 1 (label 6) is one the CNN misclassifies; y is its prediction, so Q = 1 too
        images = [findfirst(==(label), y_train) for label in 1:10]
        @test 1 in images
        for i in images
            q, qf = PAE.sdp(sdp_criterion(i), full), PAE.sdp(fresh(i), full)
            println("image $i: dataset label $(y_train[i]), predicted $(predicted(i)), Q(full) = $q, fresh $qf")
            @test q == 1.0 && qf == 1.0
        end
        @test any(predicted(i) != y_train[i] for i in images)   # the prediction is really used
    end

    @testset "fused vs generic within 4σ" begin
        for image_idx in (62, 1), m in probe_masks(784)
            q1 = PAE.sdp(fresh(image_idx), m)
            q2 = PAE.sdp(generic_criterion(image_idx), m)
            println("image $image_idx, |mask| = $(length(m)): fused $q1, generic $q2")
            @test abs(q1 - q2) ≤ mc_tol(q1, q2, n)
        end
    end

    @testset "fresh samples per call unless the seed is fixed" begin
        # masks whose SDP is strictly between 0 and 1, so repeated estimates can differ
        masks = [m for m in probe_masks(784) if 0.05 < PAE.sdp(generic_criterion(62), m) < 0.95]
        @test !isempty(masks)

        c = fresh(62)
        @test any(PAE.sdp(c, m) != PAE.sdp(c, m) for m in masks)

        c = sdp_criterion(62)                       # default: seed 1, fixed
        @test c.fixed_seed
        @test all(PAE.sdp(c, m) == PAE.sdp(c, m) for m in masks)
        c2 = sdp_criterion(62; seed = 1)
        @test all(PAE.sdp(c, m) == PAE.sdp(c2, m) for m in masks)
        c3 = sdp_criterion(62; seed = 2)
        @test any(PAE.sdp(c, m) != PAE.sdp(c3, m) for m in masks)

        # the same seed without fixing it: same first draw, then it advances
        a, b = sdp_criterion(62; seed = 5, fixed_seed = false), sdp_criterion(62; seed = 5, fixed_seed = false)
        m = first(masks)
        @test PAE.sdp(a, m) == PAE.sdp(b, m)
        @test_throws ArgumentError sdp_criterion(62; seed = nothing, fixed_seed = true)
    end

    @testset "verify re-estimates the result with fresh samples" begin
        v = verify_criterion(62)
        @test !v.fixed_seed && v.kernel.n_batches * v.kernel.batch_size == VERIFY_SAMPLES
        superpixels = PAE.grid_superpixels(28, 28, 4, 4)
        p = PAE.on_superpixels(ExplanationProblem(sdp_criterion(62), 0.1), superpixels)
        r = search(BackwardSearch(time_limit = 300.0), p; verify = PAE.SuperpixelCriterion(v, superpixels))
        @test r.valid && !r.timed_out && r.R ≤ 0.1
        @test 0 ≤ r.final_R ≤ 1 && r.final_valid == (r.final_R ≤ 0.1)
        println("backward over all 49 superpixels: $(length(r.mask)) superpixels, SDP search $(1 - r.R), final $(1 - r.final_R)")
    end
end
