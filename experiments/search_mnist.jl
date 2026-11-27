# Explain one MNIST digit: forward search over pixels and over 4×4 superpixels, then backward
# pruning. Replaces tests/vaeac_search.jl (now in legacy/scripts). Run on an A100 node from
# the repo root (see scripts/gpu_env.sh), cell by cell or as
#   julia --project=. experiments/search_mnist.jl
#
# During the search every SDP estimate reuses the same samples (fixed seed); the result is
# then re-estimated with VERIFY_SAMPLES fresh samples ("final").
#
# After each search the result is appended to results/search_mnist_img<idx>_<time>.csv and
# then drawn to results/figures/img<idx>_<search>_<time>.png (a failed figure is reported but
# does not stop the run). PAE_TIME_LIMIT sets the seconds per search (default 600),
# PAE_RESULTS_DIR the output directory (default results/).
include(joinpath(@__DIR__, "setup_mnist_vaeac.jl"))
include(joinpath(@__DIR__, "plot_explanation.jl"))
using Dates

image_idx = 62
time_limit = parse(Float64, get(ENV, "PAE_TIME_LIMIT", "600"))
ε = 0.1                                                      # valid iff SDP ≥ 0.9
problem = ExplanationProblem(sdp_criterion(image_idx), ε)
verify = verify_criterion(image_idx)
heuristic = Lookahead(floor = 0.01)                          # = old ShapleyHeuristic(…, 0.99, …)
println("image $image_idx: predicted $(predicted(image_idx)), dataset label $(y_train[image_idx]); ",
        "$N_SAMPLES samples in the search, $VERIFY_SAMPLES for the final estimate")

stamp = Dates.format(now(), "yyyymmdd_HHMMSS")
results_dir = get(ENV, "PAE_RESULTS_DIR", joinpath(@__DIR__, "..", "results"))
csv_path = joinpath(results_dir, "search_mnist_img$(image_idx)_$stamp.csv")
mkpath(results_dir)
open(csv_path, "w") do f
    println(f, "search,image_idx,predicted,label,n_samples,verify_samples,size,pixels,sdp_search,sdp_final,",
            "valid,final_valid,n_evals,time_seconds,timed_out,mask")
end
vaeac_cpu = load_vaeac_cpu(joinpath(MODELS, "small_new_vaeac.jls"))

# print, append to the CSV, then plot
function record(name, r; superpixels = nothing)
    px = superpixels === nothing ? r.mask : PAE.lift(superpixels, r.mask)
    println("$name: size = $(length(r.mask)), SDP search = $(round(1 - r.R, digits = 4)), ",
            "SDP final = $(round(1 - r.final_R, digits = 4)), valid = $(r.valid), ",
            "final_valid = $(r.final_valid), evals = $(r.n_evals), ",
            "time = $(round(r.time, digits = 1))s, timed_out = $(r.timed_out)")
    open(csv_path, "a") do f
        println(f, join((name, image_idx, predicted(image_idx), y_train[image_idx], N_SAMPLES, VERIFY_SAMPLES,
                         length(r.mask), length(px), round(1 - r.R, digits = 4), round(1 - r.final_R, digits = 4),
                         r.valid, r.final_valid, r.n_evals, round(r.time, digits = 1), r.timed_out,
                         join(collect(r.mask), " ")), ","))
    end
    println("saved results: ", csv_path)
    try_plot_search_result(joinpath(results_dir, "figures"), name, image_idx, X_train[:, image_idx],
                           predicted(image_idx), r; superpixels, vaeac = vaeac_cpu, classifier = cls_cpu, stamp)
end

## forward search over pixels, starting from one random pixel (as the old script did)
reset_timer!(PAE.to)
r = search(ForwardSearch(; heuristic, time_limit, verbose = true), problem;
           init = PAE.mask_from(784, [rand(MersenneTwister(image_idx), 1:784)]), verify)
record("pixels", r)
show(PAE.to); println()

## backward pruning of the forward result (old refine_with_backward = true)
if r.valid
    b = search(BackwardSearch(; time_limit, verbose = true), problem; init = r.mask, verify)
    record("backward", b)
    println("backward removed $(length(r.mask) - length(b.mask)) of $(length(r.mask)) pixels")
end

## forward search over 4×4 superpixels, then backward pruning
superpixels = PAE.grid_superpixels(28, 28, 4, 4)
sp_problem = PAE.on_superpixels(problem, superpixels)
sp_verify = PAE.SuperpixelCriterion(verify, superpixels)
reset_timer!(PAE.to)
r_sp = search(ForwardSearch(; heuristic, time_limit, verbose = true), sp_problem; verify = sp_verify)
record("superpixels", r_sp; superpixels)
if r_sp.valid
    b_sp = search(BackwardSearch(; time_limit, verbose = true), sp_problem; init = r_sp.mask, verify = sp_verify)
    record("backward_superpixels", b_sp; superpixels)
end
show(PAE.to); println()
