# Records the outputs of the PRE-REFACTOR code (CPU parts) into baseline_cpu.jls.
# Uses the old API, so it only runs on commit a1c44a9 or earlier:
#   git checkout a1c44a9 && julia --project=. test/regression/record_cpu.jl
include("common.jl")
import ProbAbEx as PAE

base = Dict{String,Any}()

# ---------------------------------------------------------------- searches on a toy criterion
# `calls` records every criterion evaluation in program order as (:valid | :h, mask)
function toy_callables(n; ϵ = 0.9, ϵh = 0.99, seed = 1)
    acc = toy_acc(n; seed)
    calls = Tuple{Symbol,Any}[]
    isvalid = ii -> (push!(calls, (:valid, ii)); acc(ii) ≥ ϵ)
    heur = ii -> (push!(calls, (:h, ii)); max(ϵh - acc(ii), 0))
    isvalid, heur, calls
end

# only first-solution mode: the exhaustive mode pushes duplicate paths and grows factorially
for (n, init_ii, first) in ((30, Int[], true), (30, [3], true), (25, [17], true))
    sm = PAE.Subset_minimal(identity, zeros(n), 1, n)
    isvalid, heur, calls = toy_callables(n)
    sol = PAE.forward_search(sm, mask_from(n, init_ii), isvalid, heur;
                             refine_with_backward = false, terminate_on_first_solution = first)
    base["toy_forward/n=$n/init=$init_ii/first=$first"] = (; sol, calls)
    println("toy_forward n=$n first=$first: ", length(calls), " calls"); flush(stdout)
end

# backward_search (and forward_search with refine_with_backward = true) is not recorded:
# expand_bcwd returns the whole stack, which backward_search then filters and appends to
# itself, so the stack doubles every step and the search never terminates.

# ---------------------------------------------------------------- superpixels
# (old API: here grid_superpixels returns the label matrix, now grid_superpixel_labels)
labels = PAE.grid_superpixels(28, 28, 4, 4)
sp_map, n_sp = PAE.build_sp_map(labels)
base["superpixels/labels"] = labels
base["superpixels/sp_map"] = sp_map
base["superpixels/expand"] = [PAE.expand_sp_to_pixels(mask_from(n_sp, ii), sp_map) for ii in ([1], [2, 9, 49], 1:n_sp)]

let n = 784
    acc = toy_acc(n)
    calls = Tuple{Symbol,Any}[]
    sm = PAE.Subset_minimal(identity, zeros(n), 1)
    sp_sm = PAE.SPSubsetMinimal(sm, n_sp)
    isvalid = sp -> (px = PAE.expand_sp_to_pixels(sp, sp_map); push!(calls, (:valid, px)); acc(px) ≥ 0.9)
    heur = sp -> (px = PAE.expand_sp_to_pixels(sp, sp_map); push!(calls, (:h, px)); max(0.99 - acc(px), 0))
    sol = PAE.forward_search(sp_sm, mask_from(n_sp, Int[]), isvalid, heur;
                             refine_with_backward = false, terminate_on_first_solution = true)
    base["superpixels/toy_forward"] = (; sol, calls)
end

# ---------------------------------------------------------------- samplers
xₛ, yₛ = mnist_binary(62)
masks = probe_masks(784)

base["uniform/samples"] = map(enumerate(masks)) do (k, m)
    Random.seed!(k)
    PAE.sample_all(PAE.condition(PAE.UniformDistribution(), xₛ, m), 20)
end

# ---------------------------------------------------------------- criteria (Uniform + CPU CNN)
_, cnn = cpu_cnn()
base["criterium_sdp/uniform"] = map(enumerate(masks)) do (k, m)
    Random.seed!(100 + k)
    PAE.criterium_sdp(cnn, xₛ, yₛ, m, PAE.UniformDistribution(), 500)
end
base["criterium_ep/uniform"] = map(enumerate(masks)) do (k, m)
    Random.seed!(200 + k)
    PAE.criterium_ep(cnn, xₛ, yₛ, m, PAE.UniformDistribution(), 500)
end

out = isempty(ARGS) ? BASELINE_CPU : ARGS[1]
serialize(out, base)
println("saved ", length(base), " entries to ", out)
foreach(k -> println("  ", k), sort(collect(keys(base))))
