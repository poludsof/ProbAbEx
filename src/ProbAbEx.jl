module ProbAbEx

using LinearAlgebra, Random, Serialization, Statistics
using StaticBitSets, StatsBase, TimerOutputs
using MLDatasets, MLUtils, OneHotArrays
using Lux, NNlib, Optimisers, Reactant, Enzyme
import ColorTypes, JpegTurbo

const to = TimerOutput()

# ---- core: contracts between search and score layers (no NN, no data)
include("core/interface.jl")

# ---- search layer: only sees ExplanationProblem + heuristic
include("search/forward.jl")
include("search/backward.jl")
include("search/beam.jl")
include("search/floating.jl")

# ---- heuristics and superpixels: generic, they only use the criterion interface
include("heuristics/lookahead.jl")
include("superpixels/superpixels.jl")

export AbstractCriterion, ExplanationProblem, AbstractHeuristic, Blind, AbstractSearch,
       ForwardSearch, BackwardSearch, BeamSearch, FloatingSearch, SearchResult, search, criterion_value, nfeatures,
       Lookahead, Superpixels, grid_superpixels, SuperpixelCriterion, on_superpixels, lift,
       AbstractSDP, SampledSDP, SampledEP, SeededCriterion, predicted_label, FusedVAEACSDP, LuxClassifier, load_classifier

# ---- data
include("data/mnist.jl")
include("data/celeba.jl")

# ---- models: conditional distributions p(x | x_S) with condition / sample_all
export UniformDistribution
export BernoulliMixture
include("models/uniform.jl")
include("models/bernoulli_mixture.jl")
include("models/vaeac.jl")
include("models/vaeac_sampler.jl")

# ---- criteria: R(mask) for a black-box classifier
include("criteria/sdp.jl")
include("criteria/seeded.jl")

# ---- adapters: the only files that know the classifier is a Lux network
include("adapters/mnist_cnn.jl")
include("adapters/lux_classifier.jl")
include("adapters/vaeac_fused.jl")

end
