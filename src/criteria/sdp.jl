# Criteria built on the same-decision probability (SDP)
#
#   Q(S) = P_{x ~ p(x | x_S = xₛ_S)} [ argmax f(x) = y ],   R(S) = 1 - Q(S)
#
# so "R ≤ ε" means "SDP ≥ 1 - ε". Every AbstractSDP estimates this same Q and differs only in
# how, which keeps them comparable. The classifier `f` is any callable that maps a batch of
# samples (one per column, in the model's encoding) to a matrix of class scores.

"""
    AbstractSDP <: AbstractCriterion

Subtypes implement `sdp(c, mask) -> Q ∈ [0, 1]`; `criterion_value` is `1 - Q`.
"""
abstract type AbstractSDP <: AbstractCriterion end

function sdp end

criterion_value(c::AbstractSDP, m) = 1 - sdp(c, m)

"""
    SampledSDP(model, classifier, xₛ, y, n)

Monte Carlo estimate from `n` samples of any model with `condition` / `sample_all`.
"""
struct SampledSDP{M,F,X} <: AbstractSDP
    model::M
    classifier::F
    xₛ::X
    y::Int
    n::Int
end

nfeatures(c::SampledSDP) = length(c.xₛ)
sdp(c::SampledSDP, m) = sdp_score(c.classifier(sample_all(condition(c.model, c.xₛ, m), c.n)), c.y)

"""
    SampledEP(model, classifier, xₛ, y, n)

Expected probability of class `y` (mean softmax) over `n` samples; R = 1 - EP.
A different quantity from the SDP, so it is not an `AbstractSDP`.
"""
struct SampledEP{M,F,X} <: AbstractCriterion
    model::M
    classifier::F
    xₛ::X
    y::Int
    n::Int
end

nfeatures(c::SampledEP) = length(c.xₛ)
criterion_value(c::SampledEP, m) = 1 - ep_score(c.classifier(sample_all(condition(c.model, c.xₛ, m), c.n)), c.y)

"""
    predicted_label(classifier, x)

The class the classifier assigns to a single input `x`; explanations are usually about this
label rather than the dataset label.
"""
predicted_label(classifier, x) = argmax(vec(classifier(x)))

# fraction of samples classified as y (first maximum wins)
function sdp_score(logits, y::Integer)
    ŷ = onecold(logits)
    sum(==(y), ŷ) / length(ŷ)
end

ep_score(logits, y::Integer) = mean(softmax(logits)[y, :])
