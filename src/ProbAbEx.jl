module ProbAbEx

# using CUDA
using Lux
using JuMP
using HiGHS
using LinearAlgebra
using MLDatasets
using StatsBase
using MLUtils
# using Base.Iterators: partition
using Statistics
using StaticBitSets
# using Base
using TimerOutputs
using Optimisers
using Serialization
# using DataStructures
# using Distributions
using Random
# using ADTypess
# using FileIO
# using ImageTransformations
# using ImageCore
using NNlib
using Reactant
using Enzyme
using Revise
# using ColorTypes
using OneHotArrays # to replace Flux.onehot

const to = TimerOutput()

# ---- core: contracts between search and score layers (no NN, no data)
include("core/interface.jl")

# ---- search layer: only sees ExplanationProblem + heuristic
include("search/forward.jl")
include("search/backward.jl")

# ---- heuristics and patches: generic, they only use the criterion interface
include("heuristics/lookahead.jl")
include("patches/patches.jl")

export AbstractCriterion, ExplanationProblem, AbstractHeuristic, Blind, AbstractSearch,
       ForwardSearch, BackwardSearch, SearchResult, search, criterion_value, nfeatures,
       Lookahead, Patches, grid_patches, PatchedCriterion, on_patches, lift,
       AbstractSDP, SampledSDP, SampledEP, FusedVAEACSDP, LuxClassifier, load_classifier

# ---- data
include("data/mnist.jl")

# ---- models: conditional distributions p(x | x_S) with condition / sample_all
export UniformDistribution
export BernoulliMixture
include("models/uniform.jl")
include("models/bernoulli_mixture.jl")
include("models/vaeac.jl")
include("models/vaeac_sampler.jl")

# ---- criteria: R(mask) for a black-box classifier
include("criteria/sdp.jl")

# ---- adapters: the only files that know the classifier is a Lux network
include("adapters/mnist_cnn.jl")
include("adapters/lux_classifier.jl")
include("adapters/vaeac_fused.jl")

# ---- old API (Subset_minimal + closures), kept until the scripts are migrated
include("old_api/subset_minimal.jl")
include("old_api/criterium.jl")
include("old_api/forward_search.jl")
include("old_api/backward_search.jl")
include("old_api/heuristics_criteria.jl")

end
