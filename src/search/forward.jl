"""
    ForwardSearch(; heuristic = Blind(), strategy = :bestfirst, time_limit = Inf,
                    first_solution = true, exclude_supersets = true, only_smaller = true,
                    verbose = false)

Forward search: start from `init` (empty by default) and add one feature at a time until
the mask is valid. Candidates are ranked with `feature_scores(heuristic, …, Add(), …)`.

- `strategy = :bestfirst`: always expand the open mask with the lowest score, over all
  masks generated so far. With `first_solution = false` it keeps searching for smaller
  solutions (`exclude_supersets`, `only_smaller` prune that search).
- `strategy = :greedy`: commit to the best-ranked addition at every step (first one on
  ties); one path, so the `first_solution` options do not apply. This is the path of
  `BeamSearch(beam_width = 1)`.

`time_limit` is checked before each step; on timeout the best mask found so far is returned.
"""
Base.@kwdef struct ForwardSearch{H<:AbstractHeuristic} <: AbstractSearch
    heuristic::H = Blind()
    strategy::Symbol = :bestfirst
    time_limit::Float64 = Inf
    first_solution::Bool = true
    exclude_supersets::Bool = true
    only_smaller::Bool = true
    verbose::Bool = false
end

function run_search(alg::ForwardSearch, problem::ExplanationProblem; init = empty_mask(nfeatures(problem)))
    alg.strategy === :bestfirst && return _bestfirst_forward(alg, problem, init)
    alg.strategy === :greedy && return _greedy_forward(alg, problem, init)
    throw(ArgumentError("ForwardSearch strategy must be :bestfirst or :greedy, got :$(alg.strategy)"))
end

function _greedy_forward(alg::ForwardSearch, problem, init)
    p = counted(problem)
    n = nfeatures(p)
    M = typeof(init)
    solutions = M[]
    mask = init
    R = NaN
    start = time()
    result(valid, timed_out) = SearchResult(mask, valid, R, solutions, p.criterion.count, time() - start, timed_out)

    @timeit to "forward search" while true
        time() - start > alg.time_limit && return result(false, true)
        R = @timeit to "isvalid" Float64(criterion_value(p, mask))
        if R ≤ p.ε
            push!(solutions, mask)
            alg.verbose && println("valid mask of size $(length(mask)) found after $(round(time() - start, digits = 1))s")
            return result(true, false)
        end
        candidates = setdiff(1:n, mask)
        isempty(candidates) && return result(false, false)
        scores = @timeit to "heuristic" feature_scores(alg.heuristic, p, mask, Add(), candidates)
        alg.verbose && println("size $(length(mask)), R $(round(R, digits = 4)), ",
                               "evals $(p.criterion.count), $(round(time() - start, digits = 1))s")
        mask = push(mask, candidates[argmin(scores)])
        R = NaN   # not evaluated yet
    end
end

function _bestfirst_forward(alg::ForwardSearch, problem, init)
    p = counted(problem)
    n = nfeatures(p)
    M = typeof(init)
    stack = [(0.0, init)]
    closed = Set{M}()
    solutions = M[]
    smallest = typemax(Int)
    ii = init
    Rs = Dict{M,Float64}()   # criterion values of the masks checked for validity
    start = time()
    result(mask, valid, timed_out) =
        SearchResult(mask, valid, get(Rs, mask, NaN), solutions, p.criterion.count, time() - start, timed_out)

    @timeit to "forward search" while !isempty(stack)
        time() - start > alg.time_limit && return result(_smallest(solutions, ii), !isempty(solutions), true)

        sort!(stack, by = x -> -x[1])
        h, ii = pop!(stack)
        push!(closed, ii)

        alg.only_smaller && length(ii) ≥ smallest && continue
        alg.exclude_supersets && any(s -> issubset(s, ii), solutions) && continue

        R = @timeit to "isvalid" Rs[ii] = Float64(criterion_value(p, ii))
        if R ≤ p.ε
            push!(solutions, ii)
            alg.verbose && println("valid mask of size $(length(ii)) found after $(round(time() - start, digits = 1))s")
            alg.first_solution && return result(ii, true, false)
            smallest = min(smallest, length(ii))
            continue
        end
        alg.verbose && println("size $(length(ii)), heuristic $(round(h, digits = 4)), ",
                               "evals $(p.criterion.count), $(round(time() - start, digits = 1))s")

        candidates = [i for i in setdiff(1:n, ii) if push(ii, i) ∉ closed]
        scores = @timeit to "heuristic" feature_scores(alg.heuristic, p, ii, Add(), candidates)
        for (i, s) in zip(candidates, scores)
            push!(stack, (s, push(ii, i)))
        end
    end
    result(_smallest(solutions, ii), !isempty(solutions), false)
end

_smallest(solutions, fallback) = isempty(solutions) ? fallback : argmin(length, solutions)
