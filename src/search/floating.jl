"""
    FloatingSearch(; heuristic = Blind(), period = 1, final_prune = false, time_limit = Inf,
                     verbose = false)

Sequential floating forward search (SFFS, Pudil et al. 1994), adapted to explanations:

1. Forward step: add the best-ranked feature by `feature_scores(heuristic, …, Add(), …)`,
   as in `ForwardSearch(strategy = :greedy)`.
2. After every `period` additions, conditional backward steps: rank the features of the
   mask by `feature_scores(heuristic, …, Remove(), …)`, excluding the most recently added
   feature, and evaluate removing the best-ranked one. If the smaller mask is valid, it is
   the result; if its R is lower than the best R of any visited mask of that size, the
   removal is accepted and the next one is tried; otherwise the backward phase ends.
3. Stop when the mask is valid, when no feature can be added, or on `time_limit`.

`best_R[k]` only records masks the search visits (the current mask and accepted removals),
not the evaluations a heuristic makes while ranking. Every accepted removal lowers one of
these values, so the search cannot cycle. With `period = typemax(Int)` it is exactly greedy
ForwardSearch. `final_prune = true` runs `BackwardSearch(strategy = :greedy)` with the same
heuristic on the final valid mask (its evaluations and time are included).

`time_limit` is checked before each forward and each backward step.
"""
Base.@kwdef struct FloatingSearch{H<:AbstractHeuristic} <: AbstractSearch
    heuristic::H = Blind()
    period::Int = 1
    final_prune::Bool = false
    time_limit::Float64 = Inf
    verbose::Bool = false
end

function run_search(alg::FloatingSearch, problem::ExplanationProblem; init = empty_mask(nfeatures(problem)))
    alg.period ≥ 1 || throw(ArgumentError("FloatingSearch period must be ≥ 1, got $(alg.period)"))
    p = counted(problem)
    n = nfeatures(p)
    M = typeof(init)
    solutions = M[]
    Rs = Dict{M,Float64}()                    # every mask the search evaluates
    R(m) = get!(() -> Float64(criterion_value(p, m)), Rs, m)
    best_R = Dict{Int,Float64}()              # lowest R of a visited mask of each size
    record!(m) = (best_R[length(m)] = min(get(best_R, length(m), Inf), Rs[m]))
    mask = init
    added = 0                                 # forward additions since the last backward phase
    last_added = 0                            # excluded from the backward phase (0: none yet)
    start = time()
    timed_out() = time() - start > alg.time_limit
    log(msg) = alg.verbose && println(msg, ", size $(length(mask)), evals $(p.criterion.count), ",
                                      "$(round(time() - start, digits = 1))s")

    function finish(valid, timed)
        valid && push!(solutions, mask)
        r = SearchResult(mask, valid, get(Rs, mask, NaN), solutions, p.criterion.count, time() - start, timed)
        valid && alg.final_prune || return r
        b = run_search(BackwardSearch(heuristic = alg.heuristic, strategy = :greedy, verbose = alg.verbose,
                                      time_limit = alg.time_limit - (time() - start)), problem; init = mask)
        SearchResult(b.mask, b.valid, b.R, unique!(vcat(solutions, b.solutions)), r.n_evals + b.n_evals,
                     time() - start, b.timed_out)
    end

    @timeit to "floating search" while true
        timed_out() && return finish(false, true)
        @timeit to "isvalid" R(mask)
        record!(mask)
        Rs[mask] ≤ p.ε && return finish(true, false)

        if added ≥ alg.period                 # conditional backward steps
            added = 0
            while true
                timed_out() && return finish(false, true)
                features = [f for f in mask if f != last_added]
                isempty(features) && break
                scores = @timeit to "heuristic" feature_scores(alg.heuristic, p, mask, Remove(), features)
                child = pop(mask, features[argmin(scores)])
                Rc = @timeit to "isvalid" R(child)
                if Rc ≤ p.ε || Rc < get(best_R, length(child), Inf)
                    mask = child
                    record!(mask)
                    log("removed a feature, R $(round(Rc, digits = 4))")
                    Rc ≤ p.ε && return finish(true, false)
                else
                    break
                end
            end
        end

        candidates = setdiff(1:n, mask)       # forward step, as greedy ForwardSearch
        isempty(candidates) && return finish(false, false)
        scores = @timeit to "heuristic" feature_scores(alg.heuristic, p, mask, Add(), candidates)
        last_added = candidates[argmin(scores)]
        mask = push(mask, last_added)
        added += 1
        log("added a feature")
    end
end
