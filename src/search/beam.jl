"""
    BeamSearch(; heuristic = Blind(), beam_width = 5, branch_size = typemax(Int),
                 time_limit = Inf, first_solution = true, exclude_supersets = true,
                 only_smaller = true, verbose = false)

Forward beam search: keep the `beam_width` best masks of each size. Every level, each
beam mask ranks its additions with `feature_scores(heuristic, …, Add(), …)` and keeps its
`branch_size` best children; the children of all beam masks are merged (a child reached
twice keeps its lower score) and the `beam_width` lowest-scored ones form the next beam.
Every new beam mask is checked for validity. Ties keep the first one generated, so
`beam_width = 1` follows `ForwardSearch(strategy = :greedy)` with the same heuristic.

With `first_solution = true` the smallest valid mask of the first level that has one is
returned. Otherwise valid masks are collected and removed from the beam and the search goes
on (`exclude_supersets` / `only_smaller` drop children that cannot give a smaller solution).
`time_limit` is checked before each level.
"""
Base.@kwdef struct BeamSearch{H<:AbstractHeuristic} <: AbstractSearch
    heuristic::H = Blind()
    beam_width::Int = 5
    branch_size::Int = typemax(Int)
    time_limit::Float64 = Inf
    first_solution::Bool = true
    exclude_supersets::Bool = true
    only_smaller::Bool = true
    verbose::Bool = false
end

function run_search(alg::BeamSearch, problem::ExplanationProblem; init = empty_mask(nfeatures(problem)))
    p = counted(problem)
    n = nfeatures(p)
    M = typeof(init)
    solutions = M[]
    Rs = Dict{M,Float64}()
    seen = Set{M}([init])
    smallest = typemax(Int)
    last_mask = init
    start = time()
    result(mask, valid, timed_out) =
        SearchResult(mask, valid, get(Rs, mask, NaN), solutions, p.criterion.count, time() - start, timed_out)
    best_solution() = argmin(s -> (length(s), Rs[s]), solutions)   # first one on ties

    # checks the new beam: records valid masks, returns the masks that stay in the beam
    function check!(beam)
        keep = M[]
        for m in beam
            last_mask = m
            Rs[m] = @timeit to "isvalid" Float64(criterion_value(p, m))
            if Rs[m] ≤ p.ε
                push!(solutions, m)
                smallest = min(smallest, length(m))
            else
                push!(keep, m)
            end
        end
        keep
    end

    beam = check!([init])
    isempty(solutions) || return result(best_solution(), true, false)

    @timeit to "beam search" while !isempty(beam)
        time() - start > alg.time_limit &&
            return result(isempty(solutions) ? last_mask : best_solution(), !isempty(solutions), true)

        # children of every beam mask: (score, child), in generation order
        children = Tuple{Float64,M}[]
        index = Dict{M,Int}()
        for m in beam
            candidates = [i for i in setdiff(1:n, m) if push(m, i) ∉ seen &&
                          !(alg.exclude_supersets && any(s -> issubset(s, push(m, i)), solutions)) &&
                          !(alg.only_smaller && length(m) + 1 ≥ smallest)]
            isempty(candidates) && continue
            scores = @timeit to "heuristic" feature_scores(alg.heuristic, p, m, Add(), candidates)
            for k in sortperm(scores)[1:min(alg.branch_size, end)]
                child = push(m, candidates[k])
                if haskey(index, child)
                    j = index[child]
                    scores[k] < children[j][1] && (children[j] = (scores[k], child))
                else
                    push!(children, (scores[k], child))
                    index[child] = length(children)
                end
            end
        end
        isempty(children) && break

        beam = last.(children[sortperm(first.(children))[1:min(alg.beam_width, end)]])
        union!(seen, beam)
        found_before = length(solutions)
        beam = check!(beam)
        alg.verbose && println("size $(length(last_mask)), $(length(solutions)) solutions, ",
                               "evals $(p.criterion.count), $(round(time() - start, digits = 1))s")
        alg.first_solution && length(solutions) > found_before && return result(best_solution(), true, false)
    end
    isempty(solutions) ? result(last_mask, false, false) : result(best_solution(), true, false)
end
