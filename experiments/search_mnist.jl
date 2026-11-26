# Explain one MNIST digit: forward search over pixels and over 4×4 patches, then backward
# pruning. Replaces tests/vaeac_search.jl (now in legacy/scripts). Run on a GPU node from
# the repo root, cell by cell or as  julia --project=. experiments/search_mnist.jl
include(joinpath(@__DIR__, "setup_mnist_vaeac.jl"))

image_idx = 62
problem = ExplanationProblem(sdp_criterion(image_idx), 0.1)   # valid iff SDP ≥ 0.9
heuristic = Lookahead(floor = 0.01)                          # = old ShapleyHeuristic(…, 0.99, …)

## forward search over pixels, starting from one random pixel (as the old script did)
reset_timer!(PAE.to)
r = search(ForwardSearch(; heuristic), problem; init = PAE.mask_from(784, [rand(1:784)]))
println("pixels: valid = $(r.valid), size = $(length(r.mask)), evals = $(r.n_evals), time = $(round(r.time, digits = 1))s")
show(PAE.to)

## backward pruning of the forward result (old refine_with_backward = true)
b = search(BackwardSearch(), problem; init = r.mask)
println("pruned: valid = $(b.valid), size = $(length(b.mask))")

## forward search over 4×4 patches
patches = PAE.grid_patches(28, 28, 4, 4)
reset_timer!(PAE.to)
r_sp = search(ForwardSearch(; heuristic), PAE.on_patches(problem, patches))
println("patches: valid = $(r_sp.valid), patches = $(collect(r_sp.mask)), pixels = $(length(PAE.lift(patches, r_sp.mask)))")
show(PAE.to)
