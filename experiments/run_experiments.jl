# Mix & match experiment: every score × search × space on MNIST test images.
#   scores:   vaeac (FusedVAEACSDP), uniform (SampledSDP with UniformDistribution)
#   searches: forward_blind, forward_lookahead, lookahead_backward (backward from the
#             forward_lookahead result; its time and n_evals include the forward search)
#   spaces:   pixels, superpixels (4×4 grid)
# y is the CNN's prediction on the image; valid iff SDP ≥ 1 - ε. During the search every
# estimate reuses the same samples (fixed seed); sdp_final re-estimates the result with
# VERIFY_SAMPLES fresh samples and another seed.
#
# Run on an A100 node (see scripts/gpu_env.sh). Environment variables:
#   PAE_IMAGES      test-set indices, e.g. "1:10" or "3,7" (default 1:10)
#   PAE_RUN_DIR     output directory (default results/mix_match_<time>)
#   PAE_SPACES      which spaces, e.g. "superpixels" (default "pixels,superpixels")
#   PAE_TIME_LIMIT  seconds per search (default 300)
#   PAE_TIME_LIMIT_PIXELS  seconds per search in pixel space (default PAE_TIME_LIMIT)
#   PAE_SUMMARY_ONLY=1  only merge the per-image CSVs of PAE_RUN_DIR and write the summary
#   plus PAE_N_SAMPLES / PAE_VERIFY_SAMPLES from setup_mnist_vaeac.jl
#
# Output in PAE_RUN_DIR, per image: results_img<idx>.{csv,jls}, then the figures
# figures/<search>/img<idx>_<score>_<space>.png; for all images found so far:
# results.csv and summary.{csv,md}.
using Dates, Serialization, Statistics

const RUN_DIR = get(ENV, "PAE_RUN_DIR",
                    joinpath(@__DIR__, "..", "results", "mix_match_" * Dates.format(now(), "yyyymmdd_HHMMSS")))
const CSV_HEADER = "image_idx,predicted,label,score,search,space,size,pixels,sdp_search,sdp_final," *
                   "valid,final_valid,n_evals,time_seconds,timed_out,backward_run,mask"

# ------------------------------------------------------------------ summary
parse_bool(s) = s == "true"

"""
    write_summary(run_dir)

Merges `results_img*.csv` into `results.csv` and writes `summary.csv` / `summary.md`:
for each score × search × space, over the images, mean ± std of the mask size in pixels
(over results that were valid during the search), of the time, and the % of results that
were valid during the search and whose fresh re-estimate is valid (final_valid).
"""
function write_summary(run_dir)
    files = sort(filter(f -> occursin(r"^results_img\d+\.csv$", f), readdir(run_dir)))
    lines = reduce(vcat, [readlines(joinpath(run_dir, f))[2:end] for f in files]; init = String[])
    open(joinpath(run_dir, "results.csv"), "w") do f
        println(f, CSV_HEADER); foreach(l -> println(f, l), lines)
    end
    rows = [split(l, ",") for l in lines if !isempty(l)]
    col = Dict(name => i for (i, name) in enumerate(split(CSV_HEADER, ",")))
    get_(r, name) = r[col[name]]
    ms(v) = isempty(v) ? "–" : length(v) == 1 ? string(round(v[1], digits = 1)) :
            "$(round(mean(v), digits = 1)) ± $(round(std(v), digits = 1))"
    groups = sort(unique([(get_(r, "score"), get_(r, "search"), get_(r, "space")) for r in rows]))
    open(joinpath(run_dir, "summary.csv"), "w") do fc
        println(fc, "score,search,space,n_images,size_px_mean,size_px_std,time_mean,time_std,pct_valid_search,pct_final_valid")
        open(joinpath(run_dir, "summary.md"), "w") do fm
            println(fm, "| score | search | space | images | mask size [px] (valid only) | time [s] | % valid (search) | % final_valid |")
            println(fm, "|---|---|---|---|---|---|---|---|")
            for g in groups
                rs = filter(r -> (get_(r, "score"), get_(r, "search"), get_(r, "space")) == g, rows)
                valid = parse_bool.(get_.(rs, "valid"))
                px = [parse(Float64, get_(r, "pixels")) for (r, v) in zip(rs, valid) if v]
                t = parse.(Float64, get_.(rs, "time_seconds"))
                pv = 100 * mean(valid)
                pf = 100 * mean(parse_bool.(get_.(rs, "final_valid")))
                println(fc, join((g..., length(rs), isempty(px) ? "" : mean(px), length(px) > 1 ? std(px) : "",
                                  mean(t), length(t) > 1 ? std(t) : "", pv, pf), ","))
                println(fm, "| ", join((g..., length(rs), ms(px), ms(t), round(Int, pv), round(Int, pf)), " | "), " |")
            end
        end
    end
    println("summary of $(length(rows)) rows from $(length(files)) image(s):")
    print(read(joinpath(run_dir, "summary.md"), String))
end

if get(ENV, "PAE_SUMMARY_ONLY", "0") == "1"
    write_summary(RUN_DIR)
    exit()
end

include(joinpath(@__DIR__, "setup_mnist_vaeac.jl"))
include(joinpath(@__DIR__, "plot_explanation.jl"))

const IMAGES = let s = get(ENV, "PAE_IMAGES", "1:10")
    occursin(':', s) ? collect(range(parse.(Int, split(s, ':'))...)) : parse.(Int, split(s, ','))
end
const TIME_LIMIT = parse(Float64, get(ENV, "PAE_TIME_LIMIT", "300"))
const TIME_LIMIT_PIXELS = parse(Float64, get(ENV, "PAE_TIME_LIMIT_PIXELS", string(TIME_LIMIT)))
time_limit(space) = space == :pixels ? TIME_LIMIT_PIXELS : TIME_LIMIT
const ε = 0.1
mkpath(RUN_DIR)

# ------------------------------------------------------------------ uniform score
# The CNN compiled on the GPU for fixed batch sizes, as a black-box classifier. Uniform
# samples are in {-1,+1}; the CNN expects {0,1}.
infer(model, x, ps, st) = first(Lux.apply(model, x, ps, st))
function gpu_classifier(n)
    f = Reactant.@compile infer(cls.model, dev(zeros(Float32, 28, 28, 1, n)), cls.ps, cls.st)
    x -> Array(f(cls.model, dev(reshape(Float32.(x), 28, 28, 1, n)), cls.ps, cls.st))
end
pm1_to_01(x) = (x .+ 1f0) ./ 2f0
uniform_cls = let f = gpu_classifier(N_SAMPLES); x -> f(pm1_to_01(x)) end
uniform_verify_cls = let f = gpu_classifier(VERIFY_SAMPLES); x -> f(pm1_to_01(x)) end
uniform_criterion(x, y) = PAE.SeededCriterion(PAE.SampledSDP(PAE.UniformDistribution(), uniform_cls, x, y, N_SAMPLES), 1)
uniform_verify(x, y) = PAE.SeededCriterion(PAE.SampledSDP(PAE.UniformDistribution(), uniform_verify_cls, x, y, VERIFY_SAMPLES), 12345)
# for the figures: uniform samples conditioned on the mask, in {0,1}
uniform_samples(x, mask, n; rng) =
    reshape(pm1_to_01(PAE.sample_all(PAE.condition(PAE.UniformDistribution(), x, PAE.mask_from(784, findall(mask))), n)), 28, 28, 1, n)

const SCORES = (vaeac = (vaeac_criterion, vaeac_verify), uniform = (uniform_criterion, uniform_verify))
const SPACES = let all = (pixels = nothing, superpixels = PAE.grid_superpixels(28, 28, 4, 4))
    names = Tuple(Symbol.(split(get(ENV, "PAE_SPACES", "pixels,superpixels"), ',')))
    NamedTuple{names}(map(n -> all[n], names))
end

# ------------------------------------------------------------------ 1. search
function run_image(idx)
    x = X_test[:, idx]
    y = PAE.predicted_label(cls_cpu, x)
    csv = joinpath(RUN_DIR, "results_img$idx.csv")
    jls = joinpath(RUN_DIR, "results_img$idx.jls")
    open(f -> println(f, CSV_HEADER), csv, "w")
    records = []
    function save_row(score, search, space, sp, r; backward_run = missing)
        px = sp === nothing ? r.mask : PAE.lift(sp, r.mask)
        open(csv, "a") do f
            println(f, join((idx, y, y_test[idx], score, search, space, length(r.mask), length(px),
                             round(1 - r.R, digits = 4), round(1 - r.final_R, digits = 4), r.valid, r.final_valid,
                             r.n_evals, round(r.time, digits = 1), r.timed_out, backward_run,
                             join(collect(r.mask), " ")), ","))
        end
        push!(records, (; image_idx = idx, predicted = y, score, search, space, superpixels = sp, result = r))
        serialize(jls, records)
        println("img $idx | $score | $search | $space: size $(length(r.mask)) ($(length(px)) px), ",
                "SDP search $(round(1 - r.R, digits = 3)), final $(round(1 - r.final_R, digits = 3)), ",
                "valid $(r.valid), final_valid $(r.final_valid), evals $(r.n_evals), $(round(r.time, digits = 1))s")
        flush(stdout)
    end

    for (score, (crit, ver)) in pairs(SCORES), (space, sp) in pairs(SPACES)
        problem = ExplanationProblem(crit(x, y), ε)
        verify = ver(x, y)
        if sp !== nothing
            problem = PAE.on_superpixels(problem, sp)
            verify = PAE.SuperpixelCriterion(verify, sp)
        end
        tl = time_limit(space)
        rb = search(ForwardSearch(heuristic = PAE.Blind(seed = 0), time_limit = tl), problem; verify)
        save_row(score, :forward_blind, space, sp, rb)
        rl = search(ForwardSearch(heuristic = Lookahead(floor = 0.01), time_limit = tl), problem; verify)
        save_row(score, :forward_lookahead, space, sp, rl)
        if rl.valid
            b = search(BackwardSearch(time_limit = tl), problem; init = rl.mask, verify)
            rlb = PAE.SearchResult(b.mask, b.valid, b.R, b.final_R, b.final_valid, b.solutions,
                                   rl.n_evals + b.n_evals, rl.time + b.time, rl.timed_out || b.timed_out)
            save_row(score, :lookahead_backward, space, sp, rlb; backward_run = true)
        else   # nothing to prune: the forward result stands
            save_row(score, :lookahead_backward, space, sp, rl; backward_run = false)
        end
    end
    println("saved results: $csv\n               $jls"); flush(stdout)
    jls
end

t_start = time()
jls_files = [run_image(idx) for idx in IMAGES]
println("search phase: $(round(time() - t_start, digits = 1))s for images $IMAGES")

# ------------------------------------------------------------------ 2. summary
write_summary(RUN_DIR)

# ------------------------------------------------------------------ 3. figures
vaeac_cpu = load_vaeac_cpu(joinpath(MODELS, "small_new_vaeac.jls"))
for jls in jls_files, rec in deserialize(jls)
    try_plot_search_result(joinpath(RUN_DIR, "figures", string(rec.search)), "$(rec.search), $(rec.score), $(rec.space)",
                           rec.image_idx, X_test[:, rec.image_idx], rec.predicted, rec.result;
                           rec.superpixels, vaeac = vaeac_cpu, classifier = cls_cpu,
                           filename = "img$(rec.image_idx)_$(rec.score)_$(rec.space).png",
                           samples_fn = rec.score == :uniform ? uniform_samples : nothing)
end
println("total: $(round(time() - t_start, digits = 1))s")
