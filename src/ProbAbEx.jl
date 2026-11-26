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

struct Subset_minimal{NN, I, O, ID}
    nn::NN
    input::I
    output::O
    dims::ID
end

Subset_minimal(nn, input, output) = Subset_minimal(nn, input, output, length(input))
Subset_minimal(nn, input) = Subset_minimal(nn, input, nn(input))

include("core/interface.jl")
include("search/forward.jl")
include("search/backward.jl")

export AbstractCriterion, ExplanationProblem, AbstractHeuristic, Blind, AbstractSearch,
       ForwardSearch, BackwardSearch, SearchResult, search, criterion_value, nfeatures

include("mnist_training.jl")
include("criterium.jl")

include("dataset_prep.jl")
include("forward_search.jl")
include("backward_search.jl")
include("utilities.jl")
include("heuristics_criteria.jl")

export UniformDistribution
export BernoulliMixture
# export BatchHeuristic
include("samplers/uniform_sampler.jl")
include("samplers/mixture_sampler.jl")
include("samplers/VAEAC_training.jl")
include("samplers/VAEAC_sampler.jl")


end
