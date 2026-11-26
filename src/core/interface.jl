# The contracts between the search layer and the score layer.
#
# A search only sees an `ExplanationProblem` (number of features, R(mask), threshold ε) and
# optionally a heuristic. It never knows what a feature is or how R is computed, and a
# criterion never knows which search calls it.

# ---------------------------------------------------------------- masks
# A mask is an SBitSet over the features 1:n.
empty_mask(n::Integer) = SBitSet{cld(n, 64), UInt64}()
full_mask(n::Integer) = mask_from(n, 1:n)
mask_from(n::Integer, ii) = foldl(push, ii; init = empty_mask(n))

# ---------------------------------------------------------------- criterion
"""
    AbstractCriterion

Required:
- `criterion_value(c, mask) -> Real`: R, lower is better
- `nfeatures(c) -> Int`

Optional:
- `criterion_values(c, masks)`: evaluate many masks at once (defaults to a loop)
"""
abstract type AbstractCriterion end

function criterion_value end
function nfeatures end

criterion_values(c::AbstractCriterion, masks) = [criterion_value(c, m) for m in masks]

# ---------------------------------------------------------------- problem
"""
    ExplanationProblem(criterion, ε)

A mask is a valid explanation iff `criterion_value(criterion, mask) ≤ ε`.
"""
struct ExplanationProblem{C<:AbstractCriterion}
    criterion::C
    ε::Float64
end

nfeatures(p::ExplanationProblem) = nfeatures(p.criterion)
criterion_value(p::ExplanationProblem, m) = criterion_value(p.criterion, m)
isvalid(p::ExplanationProblem, m) = criterion_value(p.criterion, m) ≤ p.ε

# ---------------------------------------------------------------- heuristic
struct Add end
struct Remove end

"""
    AbstractHeuristic

Required:
- `feature_scores(h, problem, mask, dir::Union{Add,Remove}, candidates) -> Vector{Float64}`:
  one score per candidate feature, ≈ R after adding/removing it; lower is tried first.
  Searches only use the ranking.
"""
abstract type AbstractHeuristic end

function feature_scores end

"""
    Blind(; seed = 0)

No information: features are tried in a fixed random order drawn with `seed`.
The score also decreases with the mask size, so a best-first search goes depth-first
(greedy in that order) instead of enumerating all small masks.
"""
Base.@kwdef struct Blind <: AbstractHeuristic
    seed::Int = 0
end

function feature_scores(h::Blind, p::ExplanationProblem, mask, dir, candidates)
    n = nfeatures(p)
    rank = invperm(randperm(MersenneTwister(h.seed), n))
    Float64[rank[i] - n * length(mask) for i in candidates]
end

# ---------------------------------------------------------------- search
"""
    AbstractSearch

Required:
- `search(alg, problem; init) -> SearchResult`
"""
abstract type AbstractSearch end

function search end

"""
    SearchResult

- `mask`: the smallest valid mask found, or the last mask examined if none was valid
- `valid`: whether `mask` is a valid explanation
- `solutions`: all valid masks found (only one in first-solution mode)
- `n_evals`: number of criterion evaluations, including the heuristic's
- `time`: seconds; `timed_out`: whether the time limit stopped the search
"""
struct SearchResult{M}
    mask::M
    valid::Bool
    solutions::Vector{M}
    n_evals::Int
    time::Float64
    timed_out::Bool
end

# Counts criterion evaluations made by a search and its heuristic.
mutable struct CountingCriterion{C<:AbstractCriterion} <: AbstractCriterion
    inner::C
    count::Int
end

nfeatures(c::CountingCriterion) = nfeatures(c.inner)
criterion_value(c::CountingCriterion, m) = (c.count += 1; criterion_value(c.inner, m))
function criterion_values(c::CountingCriterion, masks)
    c.count += length(masks)
    criterion_values(c.inner, masks)
end

counted(p::ExplanationProblem) = ExplanationProblem(CountingCriterion(p.criterion, 0), p.ε)
