# Forward search on several MNIST images and thresholds; saves results/results_<time>.{jls,csv}.
# Replaces tests/experiment_result.jl (now in legacy/scripts). Run on a GPU node:
#   julia --project=. experiments/run_experiments.jl
include(joinpath(@__DIR__, "setup_mnist_vaeac.jl"))
using Dates, Serialization

struct ExperimentResult
    image_idx::Int
    predicted::Int         # the CNN's label for the image, which the explanation is about
    label::Int             # the dataset label
    threshold::Float64     # required SDP, i.e. 1 - ε
    solution::Any          # the SBitSet mask
    subset_size::Int
    sdp_search::Float64    # SDP of the solution during the search (fixed samples)
    sdp_final::Float64     # re-estimate with VERIFY_SAMPLES fresh samples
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
        criterion, verify = sdp_criterion(img_idx), verify_criterion(img_idx)
        for t in thresholds
            println("\n--- image $img_idx, SDP threshold $t ---")
            init = PAE.mask_from(784, [rand(1:784)])
            r = search(ForwardSearch(; heuristic, time_limit), ExplanationProblem(criterion, 1 - t); init, verify)
            found = r.valid && !r.timed_out
            println("found: $found | size: $(length(r.mask)) | SDP search $(round(1 - r.R, digits = 4)), ",
                    "final $(round(1 - r.final_R, digits = 4)) | time: $(round(r.time, digits = 2))s")
            if found
                push!(results, ExperimentResult(img_idx, predicted(img_idx), y_train[img_idx], t, r.mask,
                                                length(r.mask), 1 - r.R, 1 - r.final_R, r.time, true))
                found_count += 1
            end
        end
        img_idx += 1
    end

    name = "results_" * Dates.format(now(), "yyyymmdd_HHMM")
    serialize(joinpath(output_dir, name * ".jls"), results)
    open(joinpath(output_dir, name * ".csv"), "w") do f
        println(f, "image_idx,predicted,label,threshold,found,subset_size,sdp_search,sdp_final,time_seconds")
        for r in results
            println(f, join((r.image_idx, r.predicted, r.label, r.threshold, r.found, r.subset_size,
                             round(r.sdp_search, digits = 4), round(r.sdp_final, digits = 4),
                             round(r.time_seconds, digits = 4)), ","))
        end
    end
    println("saved $name.{jls,csv} to $output_dir")
    results
end

results = run_experiments(n_images = 2)
