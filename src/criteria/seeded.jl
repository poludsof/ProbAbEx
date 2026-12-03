"""
    SeededCriterion(inner, seed)

Reseeds the global RNG with `seed` before every evaluation of `inner`, so a criterion that
samples with the global RNG (e.g. `SampledSDP` with `UniformDistribution`) reuses the same
random numbers for every mask (common random numbers) and R becomes a deterministic
function of the mask.
"""
struct SeededCriterion{C<:AbstractCriterion} <: AbstractCriterion
    inner::C
    seed::Int
end

nfeatures(c::SeededCriterion) = nfeatures(c.inner)
criterion_value(c::SeededCriterion, m) = (Random.seed!(c.seed); criterion_value(c.inner, m))
