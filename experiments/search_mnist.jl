# Explain one MNIST digit: forward search over pixels and over 4×4 patches, then backward
# pruning. Replaces tests/vaeac_search.jl (now in legacy/scripts). Run on an A100 node from
# the repo root (see scripts/gpu_env.sh), cell by cell or as
#   julia --project=. experiments/search_mnist.jl
#
# During the search every SDP estimate reuses the same samples (fixed seed); the result is
# then re-estimated with VERIFY_SAMPLES fresh samples ("final").
include(joinpath(@__DIR__, "setup_mnist_vaeac.jl"))
include(joinpath(@__DIR__, "plot_explanation.jl"))

image_idx = 62
time_limit = 600.0                                           # seconds per search
ε = 0.1                                                      # valid iff SDP ≥ 0.9
problem = ExplanationProblem(sdp_criterion(image_idx), ε)
verify = verify_criterion(image_idx)
heuristic = Lookahead(floor = 0.01)                          # = old ShapleyHeuristic(…, 0.99, …)
println("image $image_idx: predicted $(predicted(image_idx)), dataset label $(y_train[image_idx]); ",
        "$N_SAMPLES samples in the search, $VERIFY_SAMPLES for the final estimate")

# after each search: results/figures/img<idx>_<search>.png (image, mask, VAEAC samples)
fig_dir = joinpath(@__DIR__, "..", "results", "figures")
vaeac_cpu = load_vaeac_cpu(joinpath(MODELS, "small_new_vaeac.jls"))
figure(name, r; patches = nothing) =
    println("figure: ", plot_search_result(fig_dir, name, image_idx, X_train[:, image_idx], predicted(image_idx), r;
                                           patches, vaeac = vaeac_cpu, classifier = cls_cpu))

report(name, r) = println("$name: size = $(length(r.mask)), SDP search = $(round(1 - r.R, digits = 4)), ",
                          "SDP final = $(round(1 - r.final_R, digits = 4)), valid = $(r.valid), ",
                          "final_valid = $(r.final_valid), evals = $(r.n_evals), ",
                          "time = $(round(r.time, digits = 1))s, timed_out = $(r.timed_out)")

## forward search over pixels, starting from one random pixel (as the old script did)
reset_timer!(PAE.to)
r = search(ForwardSearch(; heuristic, time_limit, verbose = true), problem;
           init = PAE.mask_from(784, [rand(MersenneTwister(image_idx), 1:784)]), verify)
report("pixels", r)
figure("pixels", r)
show(PAE.to); println()

## backward pruning of the forward result (old refine_with_backward = true)
if r.valid
    b = search(BackwardSearch(; time_limit, verbose = true), problem; init = r.mask, verify)
    report("pruned", b)
    figure("backward", b)
    println("backward removed $(length(r.mask) - length(b.mask)) of $(length(r.mask)) pixels")
end

## forward search over 4×4 patches, then backward pruning
patches = PAE.grid_patches(28, 28, 4, 4)
patch_problem = PAE.on_patches(problem, patches)
patch_verify = PAE.PatchedCriterion(verify, patches)
reset_timer!(PAE.to)
r_sp = search(ForwardSearch(; heuristic, time_limit, verbose = true), patch_problem; verify = patch_verify)
report("patches", r_sp)
figure("superpixels", r_sp; patches)
if r_sp.valid
    b_sp = search(BackwardSearch(; time_limit, verbose = true), patch_problem; init = r_sp.mask, verify = patch_verify)
    report("pruned patches", b_sp)
    figure("backward_superpixels", b_sp; patches)
    println("patches = $(collect(b_sp.mask)), pixels = $(length(PAE.lift(patches, b_sp.mask)))")
end
show(PAE.to); println()
