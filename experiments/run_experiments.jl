# Forward search on several MNIST images and thresholds; saves results/results_<time>.{jls,csv}.
# Replaces tests/experiment_result.jl (now in legacy/scripts). Run on a GPU node:
#   julia --project=. experiments/run_experiments.jl
include(joinpath(@__DIR__, "setup_mnist_vaeac.jl"))
using Dates, Serialization

struct ExperimentResult
    image_idx::Int
    threshold::Float64     # required SDP, i.e. 1 - ε
    solution::Any          # the SBitSet mask
    subset_size::Int
    time_seconds::Float64
    found::Bool
end

function run_experiments(; n_images = 10, thresholds = [0.9, 0.99], time_limit = 1500.0,
                           output_dir = joinpath(@__DIR__, "..", "results"))
    mkpath(output_dir)
    results = ExperimentResult[]
    heuristic = Lookahead(floor = 0.01)

    found_count = 0
    img_idx = 2
    while found_count < 2n_images && img_idx <= size(X_train, 2)
        criterion = sdp_criterion(img_idx)
        for t in thresholds
            println("\n--- image $img_idx, SDP threshold $t ---")
            init = PAE.mask_from(784, [rand(1:784)])
            r = search(ForwardSearch(; heuristic, time_limit), ExplanationProblem(criterion, 1 - t); init)
            found = r.valid && !r.timed_out
            println("found: $found | size: $(length(r.mask)) | time: $(round(r.time, digits = 2))s")
            if found
                push!(results, ExperimentResult(img_idx, t, r.mask, length(r.mask), r.time, true))
                found_count += 1
            end
        end
        img_idx += 1
    end

    name = "results_" * Dates.format(now(), "yyyymmdd_HHMM")
    serialize(joinpath(output_dir, name * ".jls"), results)
    open(joinpath(output_dir, name * ".csv"), "w") do f
        println(f, "image_idx,threshold,found,subset_size,time_seconds")
        for r in results
            println(f, "$(r.image_idx),$(r.threshold),$(r.found),$(r.subset_size),$(round(r.time_seconds, digits = 4))")
        end
    end
    println("saved $name.{jls,csv} to $output_dir")
    results
end

results = run_experiments(n_images = 2)
