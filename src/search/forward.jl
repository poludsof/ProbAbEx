"""
    ForwardSearch(; heuristic = Blind(), time_limit = Inf, first_solution = true,
                    exclude_supersets = true, only_smaller = true, verbose = false)

Best-first forward search: start from `init` (empty by default), always expand the mask
with the lowest heuristic score, and add one feature at a time until the mask is valid.
With `first_solution = false` it keeps searching for smaller solutions.
"""
Base.@kwdef struct ForwardSearch{H<:AbstractHeuristic} <: AbstractSearch
    heuristic::H = Blind()
    time_limit::Float64 = Inf
    first_solution::Bool = true
    exclude_supersets::Bool = true
    only_smaller::Bool = true
    verbose::Bool = false
end

function run_search(alg::ForwardSearch, problem::ExplanationProblem; init = empty_mask(nfeatures(problem)))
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
