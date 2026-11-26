"""
    BackwardSearch(; time_limit = Inf, first_solution = true, verbose = false)

Depth-first backward search: start from a valid `init` (all features by default) and keep
removing single features while the mask stays valid. A mask none of whose single-feature
removals is valid is subset-minimal and is returned as a solution.

To prune the result of another search: `search(BackwardSearch(), p; init = result.mask)`.
"""
Base.@kwdef struct BackwardSearch <: AbstractSearch
    time_limit::Float64 = Inf
    first_solution::Bool = true
    verbose::Bool = false
end

function run_search(alg::BackwardSearch, problem::ExplanationProblem; init = full_mask(nfeatures(problem)))
    p = counted(problem)
    M = typeof(init)
    start = time()
    solutions = M[]
    # each mask is evaluated once, even when it is reached along several paths
    Rs = Dict{M,Float64}()
    valid(m) = get!(() -> Float64(criterion_value(p, m)), Rs, m) ≤ p.ε
    result(mask, valid, timed_out) =
        SearchResult(mask, valid, get(Rs, mask, NaN), solutions, p.criterion.count, time() - start, timed_out)

    valid(init) || return result(init, false, false)
    stack = [init]
    closed = Set{M}()
    ii = init

    @timeit to "backward search" while !isempty(stack)
        time() - start > alg.time_limit && return result(_smallest(solutions, ii), !isempty(solutions), true)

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
                                   "evals $(p.criterion.count), $(round(time() - start, digits = 1))s")
            append!(stack, filter(∉(closed), valid_children))
        end
    end
    result(_smallest(solutions, ii), !isempty(solutions), false)
end
