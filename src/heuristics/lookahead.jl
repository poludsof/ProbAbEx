"""
    Lookahead(; floor = 0.0)

Scores each candidate by evaluating the criterion on the mask after the move:
`max(R(child) - floor, 0)`. Works with any criterion; the children are evaluated with one
`criterion_values` call, so criteria that batch can do it in one go.

`floor` reproduces the old `ShapleyHeuristic(…, ϵ, …)`, which scored `max(ϵ - acc, 0)`:
use `floor = 1 - ϵ` (e.g. 0.01 for ϵ = 0.99). Children with `R ≤ floor` all score 0.
"""
Base.@kwdef struct Lookahead <: AbstractHeuristic
    floor::Float64 = 0.0
end

_move(mask, i, ::Add) = push(mask, i)
_move(mask, i, ::Remove) = pop(mask, i)

function feature_scores(h::Lookahead, p::ExplanationProblem, mask, dir, candidates)
    children = [_move(mask, i, dir) for i in candidates]
    Float64[max(r - h.floor, 0) for r in criterion_values(p.criterion, children)]
end
