# Multi-layer (I3, I2, I1) explanation code and Flux-based heuristics, moved here from
# src/heuristics_criteria.jl. Not included in the module.

function ProbAbEx.expand_frwd(sm::ProbAbEx.Subset_minimal, stack, closed_list, ii::Tuple, heuristic_fun::BatchHeuristic)
    sp = heuristic_fun
    (I3, I2, I1) = ii

    accs = sp.scalar(ii)
    svals = sp.batch(ii)

    for i in setdiff(1:sm.dims[1], I3)
        new_subset = (push(I3, i), I2, I1)
        if new_subset ∉ closed_list
            # h = sp.finalize((;I₃ = svals.I₃[i], I₂ = accs.I₂, I₁ = accs.I₁))
            h = -(svals.I₃[i] + accs.I₂ + accs.I₁)
            # println("pushing1: ", h)
            push!(stack, (h, new_subset))
        end
    end

    for i in setdiff(1:sm.dims[2], I2)
        new_subset = (I3, push(I2, i), I1)
        if new_subset ∉ closed_list
            # h = sp.finalize((;I₃ = accs.I₃, I₂ = svals.I₂[i], I₁ = accs.I₁))
            h = -(accs.I₃ + svals.I₂[i] + accs.I₁)
            push!(stack, (h, new_subset))
        end
    end
    
    for i in setdiff(1:sm.dims[3], I1)
        new_subset = (I3, I2, push(I1, i))
        if new_subset ∉ closed_list
            # h = sp.finalize((;I₃ = accs.I₃, I₂ = accs.I₂, I₁ = svals.I₁[i]))
            h = -(accs.I₃ + accs.I₂ + svals.I₁[i])
            # println("pushing2: ", h)
            push!(stack, (h, new_subset))
        end
    end
    stack
end

#########################################################################################
# The code below deals with extensions to the search for minimal subset of neural network
#########################################################################################

function restrict_output(sm::Subset_minimal, ii)
    Subset_minimal(restrict_output(sm.nn, ii), sm.input, restrict_output(sm.output, ii))
end

function restrict_output(m::Chain, ii)
    Chain(m[1:end-1]..., restrict_output(m[end], ii))
end

function restrict_output(l::Dense, ii)
    Dense(restrict_output(l.weight, ii), restrict_output(l.bias, ii), l.σ)
end

restrict_output(w::Matrix, ii::SBitSet) = restrict_output(w, collect(ii))
restrict_output(w::Matrix, ii::Vector) = w[ii, :]
# restrict_output(w::CuMatrix, ii::Vector) = w[cu(ii), :]
# restrict_output(w::CuMatrix, ii::SBitSet) = restrict_output(w, collect(ii))
restrict_output(w::Vector, ii::SBitSet) = restrict_output(w, collect(ii))
restrict_output(w::Vector, ii::Vector) = w[ii]
# restrict_output(w::CuVector, ii::Vector) = w[cu(ii)]
# restrict_output(w::CuVector, ii::SBitSet) = restrict_output(w, collect(ii))
restrict_output(x::Integer, ii) = x


function accuracy_sdp3(ii::Tuple, sm::Subset_minimal, samplers, num_samples; verbose = false)
    (I3, I2, I1) = ii
    xₛ = sm.input
    h₃_h₂ = isvalid_sdp(I3, restrict_output(Subset_minimal(sm.nn[1], xₛ), I2), samplers[1], num_samples)
    h₂_h₁ = isvalid_sdp(I2, restrict_output(Subset_minimal(sm.nn[2], sm.nn[1](xₛ)), I1), samplers[2], num_samples)
    # println("AAAAAAAAAAAAAA")
    h₁_h₀ = isvalid_sdp(I1, Subset_minimal(sm.nn[3], sm.nn[1:2](xₛ), argmax(sm.output)), samplers[3], num_samples)
    # println("sm.output: ", argmax(sm.output))
    h₃_h₂ = isempty(I2) ? 0.0 : h₃_h₂
    h₂_h₁ = isempty(I1) ? 0.0 : h₂_h₁
    return(I₃ = h₃_h₂, I₂ = h₂_h₁, I₁ = h₁_h₀)
end

function isvalid_sdp3(ii::Tuple, sm, ϵ, samplers, num_samples; verbose = false)
    accs = accuracy_sdp3(ii, sm, samplers, num_samples; verbose)
    verbose && println("accuracy  = ", accs)
    all(e ≥ ϵ for e in accs)
end

# function batch_heuristic3(ii::Tuple, sm::Subset_minimal, samplers, num_samples; verbose = false)
#     (I3, I2, I1) = ii
#     xₛ = sm.input
#     h₃_h₂ = shapley_heuristic(I3, restrict_output(Subset_minimal(sm.nn[1], xₛ), I2), samplers[1], num_samples)
#     h₂_h₁ = shapley_heuristic(I2, restrict_output(Subset_minimal(sm.nn[2], sm.nn[1](xₛ)), I1), samplers[2], num_samples)
#     h₁_h₀ = shapley_heuristic(I1, Subset_minimal(sm.nn[3], sm.nn[1:2](xₛ)), samplers[3], num_samples)
#     if isempty(I2)
#         h₃_h₂ .= 0.0
#     end    
#     if isempty(I1)
#         h₂_h₁ .= 0.0
#     end    
#     return(I₃ = h₃_h₂, I₂ = h₂_h₁, I₁ = h₁_h₀)
# end

function shapley_heuristic(ii::Tuple, sm::Subset_minimal, sampler, num_samples; verbose = false)
    (I3, I2, I1) = ii

    h₃ = sm.input
    h₂ = sm.nn[1](h₃)
    h₁ = sm.nn[2](h₂)

    jj = empty_sbitset(sum(sm.dims))
    jj = foldl((r,i) -> push(r, i), I3, init = jj)
    jj = foldl((r,i) -> push(r, i + sm.dims[1]), I2, init = jj)
    jj = foldl((r,i) -> push(r, i + sm.dims[1] + sm.dims[2]), I1, init = jj)


    r = condition(sampler, vcat(h₃, h₂, h₁), jj)
    x = sample_all(r, 10_000)

    x₃ = x[1:sm.dims[1],:]
    x₂ = x[sm.dims[1]+1:sm.dims[1]+sm.dims[2],:]
    x₁ = x[sm.dims[1]+sm.dims[2]+1:end,:]

    # this checks that each inner layer can explain the output
    (;  h₃ = shapley(h₃, x₃, iscorrect(sm.nn(x₃), sm.output)),
        h₂ = shapley(h₂, x₂, iscorrect(sm.nn[2:3](x₂), sm.output)),
        h₁ = shapley(h₁, x₁, iscorrect(sm.nn[3](x₁), sm.output)),

        # the input to the neural network has to imply h₃[I2] and h₂[I1] 
        h₃_h₂ = shapley(h₃, x₃, iscorrect(sm.nn[1](x₃), h₂, I2)),
        h₃_h₁ = shapley(h₃, x₃, iscorrect(sm.nn[1:2](x₃), h₁, I1)),
        h₂_h₁ = shapley(h₂, x₂, iscorrect(sm.nn[2](x₂), h₁, I1)),
    )
end

function batch_heuristic3(ii::Tuple, sm::Subset_minimal, samplers, num_samples; verbose = false)
    (I3, I2, I1) = ii
    xₛ = sm.input
    h₃_h₂ = batch_heuristic(I3, restrict_output(Subset_minimal(sm.nn[1], xₛ), I2), samplers[1], num_samples)
    h₂_h₁ = batch_heuristic(I2, restrict_output(Subset_minimal(sm.nn[2], sm.nn[1](xₛ)), I1), samplers[2], num_samples)
    h₁_h₀ = batch_heuristic(I1, Subset_minimal(sm.nn[3], sm.nn[1:2](xₛ)), samplers[3], num_samples)
    if isempty(I2)
        h₃_h₂ .= 0.0
    end    
    if isempty(I1)
        h₂_h₁ .= 0.0
    end  
  
    return((I₃ = h₃_h₂, I₂ = h₂_h₁, I₁ = h₁_h₀))
end

"""
    shapley_heuristic2(ii::Tuple, sm::Subset_minimal, sampler, num_samples; verbose = false)

    heuristic designed to estimate accuracy_sdp2, but it uses joint_sampler instead of 
    sampling only from the input distribution. We hope that by doing so, we sample
    more interesting distributions.
"""
function shapley_heuristic2(ii::Tuple, sm::Subset_minimal, sampler, num_samples; verbose = false)
    (I3, I2, I1) = ii

    xₛ₃ = sm.input
    xₛ₂ = sm.nn[1](xₛ₃)
    xₛ₁ = sm.nn[2](xₛ₂)
    xₛ₀ = sm.nn[3](xₛ₁)

    jj = empty_sbitset(sum(sm.dims))
    jj = foldl((r,i) -> push(r, i), I3, init = jj)
    jj = foldl((r,i) -> push(r, i + sm.dims[1]), I2, init = jj)
    jj = foldl((r,i) -> push(r, i + sm.dims[1] + sm.dims[2]), I1, init = jj)


    r = condition(sampler, vcat(xₛ₃, xₛ₂, xₛ₁), jj)
    x = sample_all(r, 10_000)

    x₃ = x[1:sm.dims[1],:]
    x₂ = x[sm.dims[1]+1:sm.dims[1]+sm.dims[2],:]
    x₁ = x[sm.dims[1]+sm.dims[2]+1:end,:]


    # Then the classification should imply the first hidden units
    h₂ = sm.nn[1](x₃)
    mask₃ = iscorrect(h₂, xₛ₂, I2)
    h₃_h₂ = shapley(xₛ₃, x₃, mask₃)

    # Then these correct should imply the second row
    h₁ = sm.nn[2](h₂)
    mask₂ = iscorrect(h₁, xₛ₁, I1)
    mc = vec(mask₃)
    h₂_h₁ = shapley(xₛ₂, h₂[:,mc], mask₂[:,mc])
    # h₂_h₁ = shapley(xₛ₂, h₂, mask₂)

    h₀ = sm.nn[3](h₁)
    mask₁ = iscorrect(h₀, xₛ₀)
    mc = vec(mask₃ .* mask₂)
    # h₁_h₀ = shapley(xₛ₁, h₁, mask₁)
    h₁_h₀ = shapley(xₛ₁, h₁[:,mc], mask₁[:,mc])

    (;h₃_h₂, h₂_h₁, h₁_h₀)
end

function ProbAbEx.expand_bcwd(sm::ProbAbEx.Subset_minimal, stack, closed_list, ii::Tuple, heuristic_fun::BatchHeuristic)
    sp = heuristic_fun
    (I3, I2, I1) = ii
    for i in I3
        new_subset = (pop(I3, i), I2, I1)
        if new_subset ∉ closed_list
            hvals = accuracy_sdp2(new_subset, sp.sm, sp.sampler, sp.num_samples; verbose =  sp.verbose)
            hval = agg(hvals...)
            push!(stack, (hval, hval, new_subset))
        end
    end

    for i in I2
        new_subset = (I3, pop(I2, i), I1)
        if new_subset ∉ closed_list
            hvals = accuracy_sdp2(new_subset, sp.sm, sp.sampler, sp.num_samples; verbose =  sp.verbose)
            hval = agg(hvals...)
            push!(stack, (hval, hval, new_subset))
        end
    end
    
    for i in I1
        new_subset = (I3, I2, pop(I1, i))
        if new_subset ∉ closed_list
            hvals = accuracy_sdp2(new_subset, sp.sm, sp.sampler, sp.num_samples; verbose =  sp.verbose)
            hval = agg(hvals...)
            push!(stack, (hval, hval, new_subset))
        end
    end
    stack
end

depth_first(ii::SBitSet) = length(ii)
depth_first(ii::Tuple)  = mapreduce(length, +, ii)


function shapley_heuristic(ii::SBitSet, sm, sampler, num_samples, verbose = false)
    # println("shapley_heuristic SBitSet")
    r = condition(sampler, sm.input, ii)
    x = sample_all(r, num_samples)
    # y = Flux.onecold(sm.nn(x)) .== sm.output
    y = argmax(sm.output)
    scores = sm.nn(x)
    if size(scores, 1) == 0 || size(scores, 2) == 0
        error("Empty prediction scores — cannot compute onecold.")
    end
    ŷ = Flux.onecold(scores)
    sum(==(y), ŷ) / length(ŷ)
end

function shapley_heuristic(ii::Tuple, sm, sampler, num_samples; verbose = false)
    (I3, I2, I1) = ii
    xₛ = sm.input
    # println("shapley_heuristic")
    h₃ = shapley_heuristic(I3, Subset_minimal(sm.nn, xₛ), sampler, num_samples)
    h₂ = shapley_heuristic(I2, Subset_minimal(sm.nn[2:3], sm.nn[1](xₛ)), sampler, num_samples)
    h₁ = shapley_heuristic(I1, Subset_minimal(sm.nn[3], sm.nn[1:2](xₛ)), sampler, num_samples)

    h₃_h₂ = 0.0
    h₂_h₁ = 0.0

    if !isempty(I2)
        h₃_h₂ = shapley_heuristic(I3, restrict_output(Subset_minimal(sm.nn[1], xₛ), I2), samplers[1], num_samples)
    end 
    if !isempty(I1)
        h₂_h₁ = shapley_heuristic(I2, restrict_output(Subset_minimal(sm.nn[2], sm.nn[1](xₛ)), I1), samplers[2], num_samples)
    end    
    h₁_h₀ = shapley_heuristic(I1, Subset_minimal(sm.nn[3], sm.nn[1:2](xₛ)), samplers[3], num_samples)

        # the input to the neural network has to imply h₃[I2] and h₂[I1] 
        # h₃_h₂ = shapley_heuristic(I3, restrict_output(Subset_minimal(sm.nn[1], xₛ), I2), sampler, num_samples),
        # h₃_h₁ = shapley_heuristic(I3, restrict_output(Subset_minimal(sm.nn[2], sm.nn[1](xₛ)), I1), sampler, num_samples),
        # h₂_h₁ = shapley_heuristic(I2, (Subset_minimal(sm.nn[3], sm.nn[1:2](xₛ)), I1), sampler, num_samples),
    #
    hs = (
        h₃ = h₃,
        h₂ = h₂,
        h₁ = h₁,
        h₃_h₂ = h₃_h₂,
        h₂_h₁ = h₂_h₁,
        h₁_h₀ = h₁_h₀,
    )
    (;
    hsum = mapreduce(x -> max(0, 0.99 - x), +, hs),
    hmax = mapreduce(x -> max(0, 0.99 - x), max, hs),
    )
end
