"""
    BackwardSearch(; heuristic = Blind(), strategy = :greedy, time_limit = Inf,
                     first_solution = true, verbose = false)

Backward search, the mirror of `ForwardSearch`: start from a valid `init` (all features by
default) and remove one feature at a time while the mask stays valid. Removals are ranked
with `feature_scores(heuristic, …, Remove(), …)`. The result is subset-minimal: no single
removal keeps it valid.

- `strategy = :greedy`: at every step rank the features of the mask, remove the first one
  in that order whose removal keeps the mask valid, then rank again.
- `strategy = :passes`: rank once per pass and try every feature in that order, removing
  each one that can go; repeat passes until a pass removes nothing. Fewer heuristic calls.
- `strategy = :dfs`: depth-first over all valid single removals, shortest mask first; with
  `first_solution = false` it keeps collecting subset-minimal masks. Does not use the
  heuristic (the behavior of the original BackwardSearch).

`time_limit` is checked before each step (each tried removal for `:passes`); on timeout the
current valid mask is returned, which may not be subset-minimal yet.

To prune the result of another search: `search(BackwardSearch(), p; init = result.mask)`.
"""
Base.@kwdef struct BackwardSearch{H<:AbstractHeuristic} <: AbstractSearch
    heuristic::H = Blind()
    strategy::Symbol = :greedy
    time_limit::Float64 = Inf
    first_solution::Bool = true
    verbose::Bool = false
end

function run_search(alg::BackwardSearch, problem::ExplanationProblem; init = full_mask(nfeatures(problem)))
    alg.strategy in (:greedy, :passes, :dfs) ||
        throw(ArgumentError("BackwardSearch strategy must be :greedy, :passes or :dfs, got :$(alg.strategy)"))
    p = counted(problem)
    M = typeof(init)
    start = time()
    solutions = M[]
    # each mask is evaluated once, even when it is reached along several paths
    Rs = Dict{M,Float64}()
    valid(m) = get!(() -> Float64(criterion_value(p, m)), Rs, m) ≤ p.ε
    result(mask, valid, timed_out) =
        SearchResult(mask, valid, get(Rs, mask, NaN), solutions, p.criterion.count, time() - start, timed_out)
    timed_out() = time() - start > alg.time_limit

    valid(init) || return result(init, false, false)
    alg.strategy === :dfs && return _dfs_backward(alg, p, init, valid, solutions, result, timed_out)

    # :greedy and :passes only ever move to valid masks
    mask = init
    found(m, timed) = (push!(solutions, m); result(m, true, timed))
    rank(m) = (features = collect(m); features[sortperm(@timeit to "heuristic" feature_scores(alg.heuristic, p, m, Remove(), features))])

    @timeit to "backward search" while true
        removed = false
        if alg.strategy === :greedy
            timed_out() && return found(mask, true)
            for i in rank(mask)
                if valid(pop(mask, i))
                    mask = pop(mask, i)
                    removed = true
                    break
                end
            end
        else   # :passes
            for i in rank(mask)
                timed_out() && return found(mask, true)
                if valid(pop(mask, i))
                    mask = pop(mask, i)
                    removed = true
                end
            end
        end
        alg.verbose && println("size $(length(mask)), evals $(p.criterion.count), $(round(time() - start, digits = 1))s")
        removed || break
    end
    alg.verbose && println("subset-minimal mask of size $(length(mask)) found")
    found(mask, false)
end

function _dfs_backward(alg::BackwardSearch, p, init, valid, solutions, result, timed_out)
    stack = [init]
    closed = Set{typeof(init)}()
    ii = init
    @timeit to "backward search" while !isempty(stack)
        timed_out() && return result(_smallest(solutions, ii), !isempty(solutions), true)

        sort!(stack, by = length, rev = true)   # expand the shortest mask first
        ii = pop!(stack)
        ii ∈ closed && continue
        push!(closed, ii)

        valid_children = filter(valid, [pop(ii, i) for i in ii])
        if isempty(valid_children)
            push!(solutions, ii)
            alg.verbose && println("subset-minimal mask of size $(length(ii)) found")
            alg.first_solution && return result(ii, true, false)
        else
            alg.verbose && println("size $(length(ii)), $(length(valid_children)) valid children, ",
                                   "evals $(p.criterion.count)")
            append!(stack, filter(∉(closed), valid_children))
        end
    end
    result(_smallest(solutions, ii), !isempty(solutions), false)
end
