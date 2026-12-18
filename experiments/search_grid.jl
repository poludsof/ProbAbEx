# Search grid on MNIST with the VAEAC score:
#   searches:   forward_bestfirst ForwardSearch(strategy = :bestfirst)
#               backward_greedy BackwardSearch(strategy = :greedy) from the full mask
#               beam3           BeamSearch(beam_width = 3)
#               floating1       FloatingSearch(period = 1)
#   heuristics: blind (Blind(seed = 1)), lookahead (Lookahead(), floor = 0)
#   spaces:     pixels (ε = 0.1), superpixels (4×4 grid, ε = 0.1 and ε = 0.05: every superpixel
#               search runs once for each ε)
# Images are training images drawn at random with a fixed seed (image k = the k-th draw);
# y is the CNN's prediction. During the search every SDP estimate reuses the same samples
# (fixed seed 1); sdp_final re-estimates the result with VERIFY_SAMPLES fresh samples (seed
# 12345).
#
# Run on an A100 node (see scripts/gpu_env.sh). Environment variables:
#   PAE_IMAGES        image numbers in the random selection, e.g. "1:5" or "6,7" (default 1:5)
#   PAE_SPACES        "pixels,superpixels" (default) or one of them
#   PAE_TIME_LIMIT    seconds per search (default 360)
#   PAE_IMAGE_SEED    seed of the image selection (default 2026)
#   PAE_RUN_DIR       output directory (default results/night_<date>)
#   PAE_SUMMARY_ONLY=1  only merge the per-image CSVs of PAE_RUN_DIR and write the summary
#   plus PAE_N_SAMPLES / PAE_VERIFY_SAMPLES from setup_mnist_vaeac.jl
#
# Output in PAE_RUN_DIR: per image, results_img<k>.{csv,jls} (written after every search),
# then its figures figures/<search>/<heuristic>/img<k>_<space>_eps<ε>.png; for all images found:
# results.csv and summary.{csv,md}.
using Dates, Random, Serialization, Statistics

const RUN_DIR = get(ENV, "PAE_RUN_DIR", joinpath(@__DIR__, "..", "results", "night_" * Dates.format(now(), "yyyymmdd")))
const CSV_HEADER = "image,image_idx,predicted,search,strategy,heuristic,floor,space,eps,size,pixels,sdp_search," *
                   "sdp_final,valid,final_valid,n_evals,time_seconds,timed_out,seed,mask"

# ------------------------------------------------------------------ summary
"""
    write_summary(run_dir)

Merges `results_img*.csv` into `results.csv` and writes `summary.csv` (one row per space,
ε, search and heuristic) and `summary.md` (one table per space and ε): over the images,
mean ± std of the mask size in pixels (all runs, and final-valid runs only), of the time
and of the evaluations, and the % of runs that were valid in the search, final-valid, and
timed out.
"""
function write_summary(run_dir)
    files = sort(filter(f -> occursin(r"^results_img\d+\.csv$", f), readdir(run_dir)), by = f -> parse(Int, match(r"\d+", f).match))
    lines = reduce(vcat, [readlines(joinpath(run_dir, f))[2:end] for f in files]; init = String[])
    open(f -> (println(f, CSV_HEADER); foreach(l -> println(f, l), lines)), joinpath(run_dir, "results.csv"), "w")
    rows = [split(l, ",") for l in lines if !isempty(l)]
    col = Dict(name => i for (i, name) in enumerate(split(CSV_HEADER, ",")))
    get_(r, name) = r[col[name]]
    num(rs, name) = [parse(Float64, get_(r, name)) for r in rs]
    flag(rs, name) = [get_(r, name) == "true" for r in rs]
    ms(v) = isempty(v) ? "–" : length(v) == 1 ? string(round(v[1], digits = 1)) :
            "$(round(mean(v), digits = 1)) ± $(round(std(v), digits = 1))"
    pct(b) = round(Int, 100 * mean(b))
    key(r) = (get_(r, "space"), get_(r, "eps"), get_(r, "search"), get_(r, "heuristic"))
    groups = sort(unique(key.(rows)))
    open(joinpath(run_dir, "summary.csv"), "w") do fc
        println(fc, "space,eps,search,heuristic,n_images,size_px_mean,size_px_std,size_px_final_valid_mean,",
                "size_px_final_valid_std,time_mean,time_std,evals_mean,pct_valid,pct_final_valid,pct_timed_out")
        open(joinpath(run_dir, "summary.md"), "w") do fm
            println(fm, "Mean ± std over images. Mask size in pixels: *all* = every run (including invalid and ",
                    "timed-out masks), *final-valid* = runs whose fresh 10,000-sample SDP is ≥ 1 − ε.\n")
            for g in groups
                if g == first(groups) || g[1:2] != groups[findfirst(==(g), groups) - 1][1:2]   # new table per space and ε
                    println(fm, "\n## $(g[1]), ε = $(g[2])\n")
                    println(fm, "| search | heuristic | images | size all [px] | size final-valid [px] | time [s] | evals | % valid | % final-valid | % timed out |")
                    println(fm, "|---|---|---|---|---|---|---|---|---|---|")
                end
                rs = filter(r -> key(r) == g, rows)
                px, fv = num(rs, "pixels"), flag(rs, "final_valid")
                t, ev = num(rs, "time_seconds"), num(rs, "n_evals")
                v, to = flag(rs, "valid"), flag(rs, "timed_out")
                sd(x) = length(x) > 1 ? std(x) : ""
                println(fc, join((g..., length(rs), mean(px), sd(px), isempty(px[fv]) ? "" : mean(px[fv]), sd(px[fv]),
                                  mean(t), sd(t), mean(ev), 100mean(v), 100mean(fv), 100mean(to)), ","))
                println(fm, "| ", join((g[3:4]..., length(rs), ms(px), ms(px[fv]), ms(t), round(Int, mean(ev)),
                                        pct(v), pct(fv), pct(to)), " | "), " |")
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
using ProbAbEx: BeamSearch, FloatingSearch, Blind

parse_list(s) = occursin(':', s) ? collect(range(parse.(Int, split(s, ':'))...)) : parse.(Int, split(s, ','))
const IMAGES = parse_list(get(ENV, "PAE_IMAGES", "1:5"))
const TIME_LIMIT = parse(Float64, get(ENV, "PAE_TIME_LIMIT", "360"))
const IMAGE_SEED = parse(Int, get(ENV, "PAE_IMAGE_SEED", "2026"))
const BLIND_SEED = 1
# image k of the experiment = SELECTION[k]-th training image
const SELECTION = randperm(MersenneTwister(IMAGE_SEED), size(X_train, 2))[1:100]

# (space, superpixels, ε) for every run; PAE_SPACES selects the spaces
const RUNS = let sp4 = PAE.grid_superpixels(28, 28, 4, 4)
    all = [(:pixels, nothing, 0.1), (:superpixels, sp4, 0.1), (:superpixels, sp4, 0.05)]
    names = Symbol.(split(get(ENV, "PAE_SPACES", "pixels,superpixels"), ','))
    filter(r -> r[1] in names, all)
end
const HEURISTICS = (blind = Blind(seed = BLIND_SEED), lookahead = Lookahead())
const SEARCHES = (forward_bestfirst = h -> ForwardSearch(heuristic = h, strategy = :bestfirst, time_limit = TIME_LIMIT),
                  backward_greedy = h -> BackwardSearch(heuristic = h, strategy = :greedy, time_limit = TIME_LIMIT),
                  beam3 = h -> BeamSearch(heuristic = h, beam_width = 3, time_limit = TIME_LIMIT),
                  floating1 = h -> FloatingSearch(heuristic = h, period = 1, time_limit = TIME_LIMIT))
# BackwardSearch starts from the full mask (its default init); the others from the empty mask
strategy(s::ForwardSearch) = string(s.strategy)
strategy(s::BackwardSearch) = string(s.strategy)
strategy(s::BeamSearch) = "beam_width=$(s.beam_width)"
strategy(s::FloatingSearch) = "period=$(s.period)"
floor_of(h) = h isa Lookahead ? h.floor : ""

mkpath(RUN_DIR)
vaeac_cpu = load_vaeac_cpu(joinpath(MODELS, "small_new_vaeac.jls"))

function run_image(k)
    idx = SELECTION[k]
    x = X_train[:, idx]
    y = predicted(idx)
    csv = joinpath(RUN_DIR, "results_img$k.csv")
    jls = joinpath(RUN_DIR, "results_img$k.jls")
    open(f -> println(f, CSV_HEADER), csv, "w")
    records = []
    for (space, sp, ε) in RUNS
        problem = ExplanationProblem(vaeac_criterion(x, y), ε)
        verify = vaeac_verify(x, y)
        if sp !== nothing
            problem = PAE.on_superpixels(problem, sp)
            verify = PAE.SuperpixelCriterion(verify, sp)
        end
        for (search_name, make) in pairs(SEARCHES), (h_name, h) in pairs(HEURISTICS)
            alg = make(h)
            r = search(alg, problem; verify)
            px = sp === nothing ? r.mask : PAE.lift(sp, r.mask)
            open(csv, "a") do f   # saved before anything else happens
                println(f, join((k, idx, y, search_name, strategy(alg), h_name, floor_of(h), space, ε, length(r.mask), length(px),
                                 round(1 - r.R, digits = 4), round(1 - r.final_R, digits = 4), r.valid, r.final_valid,
                                 r.n_evals, round(r.time, digits = 1), r.timed_out, h isa Blind ? h.seed : "",
                                 join(collect(r.mask), " ")), ","))
            end
            push!(records, (; k, idx, y, search = search_name, heuristic = h_name, space, ε, superpixels = sp, result = r))
            serialize(jls, records)
            println("img $k (train $idx, class $y) | $space ε=$ε | $search_name | $h_name: size $(length(r.mask)) ",
                    "($(length(px)) px), SDP search $(round(1 - r.R, digits = 3)), final $(round(1 - r.final_R, digits = 3)), ",
                    "valid $(r.valid), final_valid $(r.final_valid), evals $(r.n_evals), $(round(r.time, digits = 1))s",
                    r.timed_out ? " (timed out)" : "")
            flush(stdout)
        end
    end
    println("saved $csv and $jls"); flush(stdout)

    # figures of this image, from the saved results; a failed figure only prints an error
    for rec in deserialize(jls)
        try_plot_search_result(joinpath(RUN_DIR, "figures", string(rec.search), string(rec.heuristic)),
                               "$(rec.search), $(rec.heuristic), $(rec.space), ε = $(rec.ε)", rec.idx,
                               X_train[:, rec.idx], rec.y, rec.result; rec.superpixels, vaeac = vaeac_cpu,
                               classifier = cls_cpu, filename = "img$(rec.k)_$(rec.space)_eps$(rec.ε).png")
    end
end

t_start = time()
for k in IMAGES
    run_image(k)
    println("image $k done after $(round(time() - t_start, digits = 1))s"); flush(stdout)
end
write_summary(RUN_DIR)
println("total: $(round(time() - t_start, digits = 1))s")
