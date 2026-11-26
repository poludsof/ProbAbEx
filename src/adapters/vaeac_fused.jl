# Fused Reactant kernels: VAEAC sampling + classifier + accuracy in one compiled call,
# so that the whole SDP estimate stays on the GPU. Moved from src/samplers/VAEAC_sampler.jl.

function accuracy_sdp_core( prior, decoder, cls_model,
                            x01, m1, ε, u,
                            ps_prior, st_prior,
                            ps_dec, st_dec,
                            ps_cls, st_cls,
                            y, ldim::Int, binary::Bool )   # y: label, an Int or traced
    n = size(ε, 2)

    onesB = ones(Float32, 1, 1, 1, n)
    x01_B = x01 .* onesB
    m_B   = m1  .* onesB

    x_masked = x01_B .* m_B

    e_x2 = reshape(Float32[1, 0], 1, 1, 2, 1)
    e_m2 = reshape(Float32[0, 1], 1, 1, 2, 1)
    prior_in = x_masked .* e_x2 .+ m_B .* e_m2 # cat(x_masked, m_B); number of channels = 2 (masked image + mask)

    prior_out, _ = Lux.apply(prior, prior_in, ps_prior, st_prior)

    # split prior output into mean and log std
    Sμ = zeros(Float32, ldim, 2ldim)
    Sσ = zeros(Float32, ldim, 2ldim)
    for i in 1:ldim
        Sμ[i, i] = 1f0
        Sσ[i, ldim + i] = 1f0
    end
    μp    = Sμ * prior_out
    logσp = clamp.(Sσ * prior_out, -5f0, 3f0)

    z = μp .+ exp.(logσp) .* ε # reparameterization trick - sample z from q(z|x_masked) using μp and logσp, shape of z is (ldim, n)

    onesHW = ones(Float32, 28, 28, 1, 1)
    z_reshaped = reshape(z, 1, 1, ldim, n)
    z_tiled = onesHW .* z_reshaped # (28, 28, ldim, n)

    C = 2 + ldim # number of channels for decoder input: masked image, mask, and latent z
    e_x = reshape(vcat(1f0, zeros(Float32, C - 1)), 1, 1, C, 1)  # one-hot encoding for masked image channel
    e_m = reshape(vcat(0f0, 1f0, zeros(Float32, C - 2)), 1, 1, C, 1) # one-hot encoding for mask channel

    # one-hot encoding for latent z channels
    E = zeros(Float32, C, ldim)
    for j in 1:ldim
        E[2 + j, j] = 1f0
    end
    E = reshape(E, 1, 1, C, ldim, 1)

    # reshape and tile z to match the spatial dimensions of the decoder input, then use E to select the appropriate channels for z in the decoder input
    z5 = reshape(z_tiled, 28, 28, 1, ldim, n)
    z_C = sum(E .* z5, dims=4)
    z_C = reshape(z_C, 28, 28, C, n)

    dec_in = x_masked .* e_x .+ m_B .* e_m .+ z_C # combine masked image, mask, and latent z into decoder input
    logits_spatial, _ = Lux.apply(decoder, dec_in, ps_dec, st_dec)
    logits_spatial = reshape(logits_spatial, 28, 28, 1, size(logits_spatial, 2)) #! ADDED for new Decoder output shape
    probs = Lux.sigmoid.(logits_spatial)

    gen = binary ? Float32.(u .< probs) : Float32.(probs) # optionally sample non-binary image
    x = x01_B .* m_B .+ gen .* (1f0 .- m_B) # combine known pixels from x01_B with generated pixels from generator

    scores, _ = Lux.apply(cls_model, x, ps_cls, st_cls)

    preds = mod1.(vec(argmax(scores, dims=1)), size(scores, 1))
    correct = Float32.(preds .== y)
    return sum(correct) / Float32(n)
end

"""
    CompiledAccLooped

The compiled kernel `accuracy_sdp_core_looped` for fixed `n_batches × batch_size` samples.
Everything that changes between calls is a traced argument: the image and mask, the label
`y` (a `ConcreteRNumber`) and the RNG state (a `ReactantRNG`, whose seed the kernel
advances in place). Only the shapes are compile-time constants.
"""
struct CompiledAccLooped
    f::Any
    n_batches::Int
    batch_size::Int
end

function accuracy_sdp_core_looped(prior, decoder, cls_model, x01, m1, ps_prior, st_prior, ps_dec, st_dec,
                                  ps_cls, st_cls, y, rng, ldim, binary, n_batches, batch_size)
    total = 0f0
    for _ in 1:n_batches
        ε = randn(rng, Float32, ldim, batch_size)
        u = rand(rng, Float32, 28, 28, 1, batch_size)
        acc = accuracy_sdp_core(prior, decoder, cls_model, x01, m1, ε, u, ps_prior, st_prior, ps_dec, st_dec, ps_cls, st_cls, y, ldim, binary)
        total += acc
    end
    return total / Float32(n_batches)
end

# RNG state on the device; `seed === nothing` draws a random seed
function device_rng(dev, seed = nothing)
    s = seed === nothing ? rand(Random.RandomDevice(), UInt64, 2) : rand(MersenneTwister(seed), UInt64, 2)
    Reactant.ReactantRNG(dev(s))
end

function build_compiled_accuracy_looped(sampler, model_cls, ps_cls, st_cls, dev, num_samples, batch_size)
    ldim = sampler.model.ldim
    n_batches = div(num_samples, batch_size)

    x01_0 = zeros(Float32, 28, 28, 1, 1) |> dev
    m1_0  = zeros(Float32, 28, 28, 1, 1) |> dev

    f = Reactant.@compile accuracy_sdp_core_looped(
        sampler.model.prior, sampler.model.decoder, model_cls,
        x01_0, m1_0,
        sampler.ps.prior, sampler.st.prior,
        sampler.ps.decoder, sampler.st.decoder,
        ps_cls, st_cls,
        Reactant.ConcreteRNumber(1), device_rng(dev, 0),
        ldim, true, n_batches, batch_size
    )
    CompiledAccLooped(f, n_batches, batch_size)
end

# SDP estimate for one mask; advances `rng`
function fused_accuracy(cal::CompiledAccLooped, sampler, model_cls, ps_cls, st_cls, xₛ, y_dev, rng, ii::SBitSet)
    @timeit to "mask+move to gpu" begin
        mask = fill(false, length(xₛ))
        for i in ii; mask[i] = true; end
        dev = sampler.dev
        x01 = reshape(clamp.(Float32.(xₛ), 0f0, 1f0), 28, 28, 1, 1) |> dev
        m1  = reshape(Float32.(mask), 28, 28, 1, 1) |> dev
    end

    @timeit to "compiled_acc_looped" cal.f(
        sampler.model.prior, sampler.model.decoder, model_cls,
        x01, m1,
        sampler.ps.prior, sampler.st.prior,
        sampler.ps.decoder, sampler.st.decoder,
        ps_cls, st_cls,
        y_dev, rng,
        sampler.model.ldim, true,
        cal.n_batches, cal.batch_size
    )
end

"""
    FusedVAEACSDP(kernel::CompiledAccLooped, sampler::VAEACSampler, classifier::LuxClassifier, xₛ, y;
                  seed = nothing, fixed_seed = false)
    FusedVAEACSDP(sampler, classifier, xₛ, y; n, batch_size, seed = nothing, fixed_seed = false)

The SDP of a VAEAC sampler with a Lux classifier, estimated by one compiled kernel that
samples, classifies and averages on the device. Estimates the same quantity as
`SampledSDP(sampler, classifier, xₛ, y, n)`. The kernel does not depend on `xₛ` or `y`, so
one kernel can be shared by the criteria of many images.

Every evaluation draws fresh samples (the RNG state advances), starting from `seed`
(random if `nothing`). With `fixed_seed = true` every evaluation reuses the samples of
`seed`, which makes R a deterministic function of the mask.
"""
struct FusedVAEACSDP{S<:VAEACSampler,C<:LuxClassifier,X,Y,R} <: AbstractSDP
    kernel::CompiledAccLooped
    sampler::S
    classifier::C
    xₛ::X
    y::Int
    y_dev::Y
    rng::R
    fixed_seed::Bool
end

function FusedVAEACSDP(kernel::CompiledAccLooped, sampler::VAEACSampler, cls::LuxClassifier, xₛ, y::Integer;
                       seed = nothing, fixed_seed = false)
    fixed_seed && seed === nothing && throw(ArgumentError("fixed_seed = true needs a seed"))
    FusedVAEACSDP(kernel, sampler, cls, xₛ, Int(y), Reactant.ConcreteRNumber(Int(y)),
                  device_rng(sampler.dev, seed), fixed_seed)
end

function FusedVAEACSDP(sampler::VAEACSampler, cls::LuxClassifier, xₛ, y; n, batch_size, kwargs...)
    kernel = build_compiled_accuracy_looped(sampler, cls.model, cls.ps, cls.st, sampler.dev, n, batch_size)
    FusedVAEACSDP(kernel, sampler, cls, xₛ, y; kwargs...)
end

nfeatures(c::FusedVAEACSDP) = length(c.xₛ)

function sdp(c::FusedVAEACSDP, m)
    rng = c.fixed_seed ? copy(c.rng) : c.rng
    acc = fused_accuracy(c.kernel, c.sampler, c.classifier.model, c.classifier.ps, c.classifier.st,
                         c.xₛ, c.y_dev, rng, m)
    @timeit to "gpu->cpu sync" Float64(Float32(acc))
end
