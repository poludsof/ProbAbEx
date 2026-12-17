# CPU-only tests (toy problems, plus the CNN on one MNIST image):  julia --project=. test/runtests.jl
using Test
import ProbAbEx as PAE
using ProbAbEx: ExplanationProblem, ForwardSearch, BackwardSearch, BeamSearch, FloatingSearch, Blind, Lookahead, search,
                criterion_value
include(joinpath(@__DIR__, "regression", "common.jl"))

# R = 1 - toy accuracy; every evaluation is logged as (:valid, mask)
struct ToyCriterion{F} <: PAE.AbstractCriterion
    n::Int
    acc::F
    log::Vector{Tuple{Symbol,Any}}
end
ToyCriterion(n; seed = 1) = ToyCriterion(n, toy_acc(n; seed), Tuple{Symbol,Any}[])
PAE.nfeatures(c::ToyCriterion) = c.n
PAE.criterion_value(c::ToyCriterion, m) = (push!(c.log, (:valid, m)); 1 - c.acc(m))

# the heuristic used by the old toy baseline: max(0.99 - acc, 0) of each child, logged as :h
struct ToyHeuristic{C} <: PAE.AbstractHeuristic
    c::C
end
PAE.feature_scores(h::ToyHeuristic, p, mask, ::PAE.Add, candidates) =
    map(candidates) do i
        child = push(mask, i)
        push!(h.c.log, (:h, child))
        max(0.99 - h.c.acc(child), 0)
    end

is_minimal(p, m) = PAE.isvalid(p, m) && all(i -> !PAE.isvalid(p, pop(m, i)), m)

@testset "ProbAbEx" begin
    @testset "forward search reproduces the old forward_search" begin
        base = deserialize(BASELINE_CPU)
        for (n, init_ii) in ((30, Int[]), (30, [3]), (25, [17]))
            old = base["toy_forward/n=$n/init=$init_ii/first=true"]
            c = ToyCriterion(n)
            r = search(ForwardSearch(heuristic = ToyHeuristic(c)), ExplanationProblem(c, 0.1);
                       init = mask_from(n, init_ii))
            @test r.valid
            @test r.mask == old.sol
            # the old search also scored the initial mask once; the new one does not
            @test old.calls[1] == (:h, mask_from(n, init_ii))
            @test c.log == old.calls[2:end]
        end
    end

    @testset "blind forward search" begin
        p = ExplanationProblem(ToyCriterion(20), 0.1)
        r1 = search(ForwardSearch(heuristic = Blind(seed = 3)), p)
        r2 = search(ForwardSearch(heuristic = Blind(seed = 3)), p)
        @test r1.valid && PAE.isvalid(p, r1.mask)
        @test r1.mask == r2.mask
    end

    @testset "backward search returns a subset-minimal mask" begin
        for n in (8, 20, 30), seed in 1:3
            p = ExplanationProblem(ToyCriterion(n; seed), 0.4)
            r = search(BackwardSearch(), p)
            @test r.valid && is_minimal(p, r.mask)
            @test r.n_evals > 0
        end
    end

    @testset "every search × heuristic × space" begin
        superpixels = PAE.grid_superpixels(6, 6, 2, 2)   # 9 superpixels over 36 features
        problems = (plain = () -> ExplanationProblem(ToyCriterion(20), 0.1),
                    superpixels = () -> PAE.on_superpixels(ExplanationProblem(ToyCriterion(36), 0.1), superpixels))
        heuristics = (blind = Blind(seed = 1), lookahead = Lookahead(),
                      lookahead_floor = Lookahead(floor = 0.05))   # the floor creates ties
        searches = (forward_bestfirst = (h, tl) -> ForwardSearch(heuristic = h, time_limit = tl),
                    forward_greedy = (h, tl) -> ForwardSearch(heuristic = h, strategy = :greedy, time_limit = tl),
                    backward_greedy = (h, tl) -> BackwardSearch(heuristic = h, time_limit = tl),
                    backward_passes = (h, tl) -> BackwardSearch(heuristic = h, strategy = :passes, time_limit = tl),
                    backward_dfs = (h, tl) -> BackwardSearch(heuristic = h, strategy = :dfs, time_limit = tl),
                    beam_1 = (h, tl) -> BeamSearch(heuristic = h, beam_width = 1, time_limit = tl),
                    beam_3 = (h, tl) -> BeamSearch(heuristic = h, beam_width = 3, time_limit = tl),
                    beam_3_all = (h, tl) -> BeamSearch(heuristic = h, beam_width = 3, first_solution = false,
                                                       time_limit = tl))
        for (pn, problem) in pairs(problems), (hn, h) in pairs(heuristics), (sn, s) in pairs(searches)
            p = problem()
            r = search(s(h, Inf), p)
            @test r.valid && PAE.isvalid(p, r.mask) && !r.timed_out
            startswith(string(sn), "backward") && @test is_minimal(p, r.mask)
            @test search(s(h, -1.0), p).timed_out
        end
    end

    @testset "BeamSearch(beam_width = 1) == greedy ForwardSearch" begin
        for n in (20, 30), seed in 1:3, h in (Blind(seed = seed), Lookahead(), Lookahead(floor = 0.05))
            p = ExplanationProblem(ToyCriterion(n; seed), 0.1)
            g = search(ForwardSearch(heuristic = h, strategy = :greedy), p)
            b = search(BeamSearch(heuristic = h, beam_width = 1), p)
            @test (b.mask, b.valid, b.R, b.n_evals) == (g.mask, g.valid, g.R, g.n_evals)
        end
        p = PAE.on_superpixels(ExplanationProblem(ToyCriterion(36), 0.1), PAE.grid_superpixels(6, 6, 2, 2))
        for h in (Blind(), Lookahead())
            g = search(ForwardSearch(heuristic = h, strategy = :greedy), p)
            b = search(BeamSearch(heuristic = h, beam_width = 1), p)
            @test (b.mask, b.valid, b.n_evals) == (g.mask, g.valid, g.n_evals)
        end
    end

    @testset "FloatingSearch" begin
        superpixels = PAE.grid_superpixels(6, 6, 2, 2)
        problems = (plain = () -> ExplanationProblem(ToyCriterion(20), 0.1),
                    superpixels = () -> PAE.on_superpixels(ExplanationProblem(ToyCriterion(36), 0.1), superpixels))
        for (pn, problem) in pairs(problems), h in (Blind(seed = 1), Lookahead()), period in (1, 3),
            final_prune in (false, true)
            p = problem()
            r = search(FloatingSearch(heuristic = h, period = period, final_prune = final_prune), p)
            @test r.valid && PAE.isvalid(p, r.mask) && !r.timed_out
            final_prune && @test is_minimal(p, r.mask)
            @test search(FloatingSearch(heuristic = h, period = period, time_limit = -1.0), p).timed_out
        end

        # without a backward phase it is greedy ForwardSearch
        for n in (20, 30), seed in 1:3, h in (Blind(seed = seed), Lookahead(), Lookahead(floor = 0.05))
            p = ExplanationProblem(ToyCriterion(n; seed), 0.1)
            g = search(ForwardSearch(heuristic = h, strategy = :greedy), p)
            f = search(FloatingSearch(heuristic = h, period = typemax(Int)), p)
            @test (f.mask, f.valid, f.R, f.n_evals) == (g.mask, g.valid, g.R, g.n_evals)
        end
        p = problems.superpixels()
        for h in (Blind(), Lookahead())
            g = search(ForwardSearch(heuristic = h, strategy = :greedy), p)
            f = search(FloatingSearch(heuristic = h, period = typemax(Int)), p)
            @test (f.mask, f.valid, f.n_evals) == (g.mask, g.valid, g.n_evals)
        end

        # R from the table of a hand-built criterion: R(mask) = 1 - acc(mask)
        table(n, R) = ToyCriterion(n, m -> 1 - R(m), Tuple{Symbol,Any}[])

        # feature 1 is a decoy that greedy forward picks first; {2, 3, 4} is valid
        decoy(m) = let k = count(in(m), (2, 3, 4)), d = 1 in m
            k == 3 ? 0.0 : (k == 0 ? (d ? 0.5 : 1.0) : k == 1 ? (d ? 0.45 : 0.6) : (d ? 0.25 : 0.3))
        end
        p = ExplanationProblem(table(6, decoy), 0.1)
        g = search(ForwardSearch(heuristic = Lookahead(), strategy = :greedy), p)
        f = search(FloatingSearch(heuristic = Lookahead(), period = 1), p)
        @test g.valid && collect(g.mask) == [1, 2, 3, 4]
        @test f.valid && collect(f.mask) == [2, 3, 4]
        @test length(f.mask) < length(g.mask)

        # the best-ranked removal of the backward phase is valid: {1, 2, 3} is not, {2, 3} is
        interfere(m) = Dict(Int[] => 1.0, [1] => 0.5, [2] => 0.6, [3] => 0.6, [1, 2] => 0.45, [1, 3] => 0.45,
                            [2, 3] => 0.0, [1, 2, 3] => 0.2)[collect(m)]
        p = ExplanationProblem(table(3, interfere), 0.1)
        @test !search(ForwardSearch(heuristic = Lookahead(), strategy = :greedy), p).valid
        f = search(FloatingSearch(heuristic = Lookahead(), period = 1), p)
        @test f.valid && collect(f.mask) == [2, 3] && f.R == 0.0

        @test_throws ArgumentError search(FloatingSearch(period = 0), problems.plain())
    end

    @testset "CelebA loader" begin
        # area resize: constants stay constant, an exact 2× downsample takes block means
        @test PAE.area_resize(fill(0.5f0, 9, 7), 4, 3) ≈ fill(0.5f0, 4, 3)
        @test PAE.area_resize(Float32[1 2 3 4; 5 6 7 8; 9 10 11 12; 13 14 15 16], 2, 2) ≈ Float32[3.5 5.5; 11.5 13.5]

        dir = PAE.celeba_dir()
        if isdir(dir)
            labels = PAE.load_celeba_labels(dir)
            @test length(labels.image_ids) == PAE.CELEBA_COUNT == size(labels.attributes, 2) == length(labels.split)
            @test length(labels.attribute_names) == 40 && "Blond_Hair" in labels.attribute_names
            # 000001.jpg: 5_o_Clock_Shadow = -1, Arched_Eyebrows = 1, Young = 1; split 0
            a(name) = labels.attributes[findfirst(==(name), labels.attribute_names), 1]
            @test labels.image_ids[1] == "000001.jpg" && !a("5_o_Clock_Shadow") && a("Arched_Eyebrows") && a("Young")
            @test labels.split[1] == 0 && labels.split[end] == 2

            img = PAE.celeba_image(joinpath(dir, "img_align_celeba", "000001.jpg"))
            @test size(img) == (64, 64, 3) && eltype(img) == UInt8 && length(unique(img)) > 50

            out = tempname() * ".jls"
            data = PAE.build_celeba_cache(; dir, out, limit = 3)
            back = PAE.load_celeba(; path = out)
            @test size(back.images) == (64, 64, 3, 3) && back.images[:, :, :, 1] == img
            @test back.attributes == labels.attributes[:, 1:3] && back.split == labels.split[1:3]
            @test back.image_ids == labels.image_ids[1:3] && back.attribute_names == labels.attribute_names
            rm(out)
        else
            @info "CelebA tests on images skipped: $dir not found"
        end
    end

    @testset "unknown strategies are rejected" begin
        p = ExplanationProblem(ToyCriterion(10), 0.1)
        @test_throws ArgumentError search(ForwardSearch(strategy = :nope), p)
        @test_throws ArgumentError search(BackwardSearch(strategy = :nope), p)
    end

    @testset "forward, then backward from the forward result" begin
        c = ToyCriterion(30)
        p = ExplanationProblem(c, 0.1)
        f = search(ForwardSearch(heuristic = ToyHeuristic(c)), p)
        b = search(BackwardSearch(), p; init = f.mask)
        @test b.valid && is_minimal(p, b.mask)
        @test issubset(b.mask, f.mask)
    end

    @testset "superpixels reproduce the old superpixel pipeline" begin
        base = deserialize(BASELINE_CPU)
        SP = PAE.grid_superpixels(28, 28, 4, 4)
        @test PAE.grid_superpixel_labels(28, 28, 4, 4) == base["superpixels/labels"]
        @test SP.groups == base["superpixels/sp_map"]
        @test [PAE.lift(SP, mask_from(49, ii)) for ii in ([1], [2, 9, 49], 1:49)] == base["superpixels/expand"]

        # old: forward_search(SPSubsetMinimal, ...) with an SP isvalid and the ShapleyHeuristic
        # pattern max(0.99 - acc, 0) on the lifted masks; new: on_superpixels + Lookahead(floor = 0.01)
        old = base["superpixels/toy_forward"]
        c = ToyCriterion(784)
        p = PAE.on_superpixels(ExplanationProblem(c, 0.1), SP)
        r = search(ForwardSearch(heuristic = PAE.Lookahead(floor = 0.01)), p)
        @test r.valid && r.mask == old.sol
        @test last.(c.log) == last.(old.calls[2:end])   # same masks evaluated in the same order
    end

    @testset "Lookahead scores" begin
        c = ToyCriterion(10)
        p = ExplanationProblem(c, 0.1)
        m = mask_from(10, [1, 2])
        @test PAE.feature_scores(PAE.Lookahead(), p, m, PAE.Add(), [3, 4]) ==
              [1 - c.acc(push(m, 3)), 1 - c.acc(push(m, 4))]
        @test PAE.feature_scores(PAE.Lookahead(), p, m, PAE.Remove(), [2]) == [1 - c.acc(mask_from(10, [1]))]
    end

    @testset "criteria reproduce criterium_sdp / criterium_ep (Uniform + CPU CNN)" begin
        base = deserialize(BASELINE_CPU)
        xₛ, yₛ = mnist_binary(62)
        cls = PAE.load_classifier(joinpath(ROOT, "models", "mnist_conv_model.jls"))
        u = PAE.UniformDistribution()
        for (k, m) in enumerate(probe_masks(784))
            Random.seed!(k)
            @test PAE.sample_all(PAE.condition(u, xₛ, m), 20) == base["uniform/samples"][k]
            Random.seed!(100 + k)
            @test criterion_value(PAE.SampledSDP(u, cls, xₛ, yₛ, 500), m) == 1 - base["criterium_sdp/uniform"][k]
            Random.seed!(200 + k)
            # EP averages Float32 softmax outputs, which differ by ~1e-8 between CPU types
            @test criterion_value(PAE.SampledEP(u, cls, xₛ, yₛ, 500), m) ≈ 1 - base["criterium_ep/uniform"][k] atol = 1e-6
        end
    end

    @testset "in-search R and re-estimation with verify" begin
        c = ToyCriterion(20)
        p = ExplanationProblem(c, 0.1)
        r = search(ForwardSearch(heuristic = ToyHeuristic(c)), p)
        @test r.R == 1 - c.acc(r.mask)
        @test isnan(r.final_R) && ismissing(r.final_valid)

        v = ToyCriterion(20; seed = 2)
        rv = search(ForwardSearch(heuristic = ToyHeuristic(c)), p; verify = v)
        @test rv.mask == r.mask && rv.R == r.R
        @test rv.final_R == 1 - v.acc(r.mask) && rv.final_valid == (rv.final_R ≤ 0.1)

        b = search(BackwardSearch(), p; init = r.mask, verify = v)
        @test b.R == 1 - c.acc(b.mask) && b.final_R == 1 - v.acc(b.mask)
    end

    @testset "SeededCriterion reuses the random numbers" begin
        noisy = ToyCriterion(10, m -> rand(), Tuple{Symbol,Any}[])
        c = PAE.SeededCriterion(noisy, 7)
        m = mask_from(10, [1, 2])
        @test criterion_value(c, m) == criterion_value(c, m)
        @test criterion_value(c, m) != criterion_value(PAE.SeededCriterion(noisy, 8), m)
        @test PAE.nfeatures(c) == 10
    end

    @testset "invalid start and time limit" begin
        p = ExplanationProblem(ToyCriterion(10), 0.1)
        @test !search(BackwardSearch(), p; init = PAE.empty_mask(10)).valid
        @test search(ForwardSearch(time_limit = -1.0), p).timed_out
    end
end
