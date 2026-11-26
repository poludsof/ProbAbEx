# Explain one MNIST digit: forward search over pixels and over 4×4 patches, then backward
# pruning. Replaces tests/vaeac_search.jl (now in legacy/scripts). Run on an A100 node from
# the repo root (see scripts/gpu_env.sh), cell by cell or as
#   julia --project=. experiments/search_mnist.jl
include(joinpath(@__DIR__, "setup_mnist_vaeac.jl"))

image_idx = 62
time_limit = 600.0                                           # seconds per search
problem = ExplanationProblem(sdp_criterion(image_idx), 0.1)   # valid iff SDP ≥ 0.9
heuristic = Lookahead(floor = 0.01)                          # = old ShapleyHeuristic(…, 0.99, …)
println("image $image_idx, label $(y_train[image_idx]), $N_SAMPLES samples per SDP estimate")

report(name, r) = println("$name: valid = $(r.valid), size = $(length(r.mask)), evals = $(r.n_evals), ",
                          "time = $(round(r.time, digits = 1))s, timed_out = $(r.timed_out)")

## forward search over pixels, starting from one random pixel (as the old script did)
reset_timer!(PAE.to)
r = search(ForwardSearch(; heuristic, time_limit, verbose = true), problem;
           init = PAE.mask_from(784, [rand(1:784)]))
report("pixels", r)
show(PAE.to); println()

## backward pruning of the forward result (old refine_with_backward = true)
if r.valid
    b = search(BackwardSearch(; time_limit, verbose = true), problem; init = r.mask)
    report("pruned", b)
end

## forward search over 4×4 patches
patches = PAE.grid_patches(28, 28, 4, 4)
reset_timer!(PAE.to)
r_sp = search(ForwardSearch(; heuristic, time_limit, verbose = true), PAE.on_patches(problem, patches))
report("patches", r_sp)
println("patches = $(collect(r_sp.mask)), pixels = $(length(PAE.lift(patches, r_sp.mask)))")
show(PAE.to); println()
