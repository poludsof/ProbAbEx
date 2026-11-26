# Fused Reactant kernels: VAEAC sampling + classifier + accuracy in one compiled call,
# so that the whole SDP estimate stays on the GPU. Moved from src/samplers/VAEAC_sampler.jl.

function accuracy_sdp_core( prior, decoder, cls_model,
                            x01, m1, ε, u,
                            ps_prior, st_prior,
                            ps_dec, st_dec,
                            ps_cls, st_cls,
                            y::Int, ldim::Int, binary::Bool )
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

function build_compiled_acc_step(sampler, model_cls, ps_cls, st_cls, dev, num_samples)
    ldim = sampler.model.ldim

    x01_0  = zeros(Float32, 28, 28, 1, 1) |> dev
    m1_0   = zeros(Float32, 28, 28, 1, 1) |> dev
    ε0     = zeros(Float32, ldim, num_samples) |> dev
    u0     = zeros(Float32, 28, 28, 1, num_samples) |> dev
    total0 = zeros(Float32) |> dev  # scalar accumulator on GPU

    Reactant.@compile acc_step(
        sampler.model.prior, sampler.model.decoder, model_cls,
        x01_0, m1_0, ε0, u0,
        sampler.ps.prior, sampler.st.prior,
        sampler.ps.decoder, sampler.st.decoder,
        ps_cls, st_cls,
        total0, 1, ldim, true
    )
end

function acc_step(prior, decoder, cls_model, x01, m1, ε, u, ps_prior, st_prior, ps_dec, st_dec, ps_cls, st_cls, total, y, ldim, binary)
    acc = accuracy_sdp_core(prior, decoder, cls_model,
                            x01, m1, ε, u,
                            ps_prior, st_prior, ps_dec, st_dec, ps_cls, st_cls,
                            y, ldim, binary)
    return total .+ acc  # addition compiled into XLA, stays on GPU
end

function accuracy_sdp(ii::SBitSet, sm, sampler, num_samples, compiled_acc,
                      model_cls, ps_cls, st_cls; verbose=false)
    mask = fill(false, length(sm.input))
    for i in ii
        mask[i] = true
    end

    dev = sampler.dev
    x01 = reshape(clamp.(Float32.(sm.input), 0f0, 1f0), 28, 28, 1, 1) |> dev
    m1  = reshape(Float32.(mask), 28, 28, 1, 1) |> dev

    ldim = sampler.model.ldim
    ε = randn(Float32, ldim, num_samples) |> dev
    u = rand(Float32, 28, 28, 1, num_samples) |> dev

    acc = compiled_acc(
        sampler.model.prior,
        sampler.model.decoder,
        model_cls,
        x01, m1, ε, u,
        sampler.ps.prior, sampler.st.prior,
        sampler.ps.decoder, sampler.st.decoder,
        ps_cls, st_cls,
        sm.output, ldim, true
    )
    verbose && println("accuracy = ", acc)
    acc
end

# function accuracy_sdp_batched(ii::SBitSet, sm, sampler, num_samples, compiled_acc,
#                                model_cls, ps_cls, st_cls, ε_dev, u_dev,
#                                fill_randn!, fill_rand!; batch_size=1000)
#     n_batches = div(num_samples, batch_size)

#     @timeit to "mask+move to gpu" begin
#         mask = fill(false, length(sm.input))
#         for i in ii; mask[i] = true; end
#         dev = sampler.dev
#         x01 = reshape(clamp.(Float32.(sm.input), 0f0, 1f0), 28, 28, 1, 1) |> dev
#         m1  = reshape(Float32.(mask), 28, 28, 1, 1) |> dev
#     end

#     total = zeros(Float32) |> dev
#     for _ in 1:n_batches
#         @timeit to "gpu randn" fill_randn!(ε_dev)
#         @timeit to "gpu rand"  fill_rand!(u_dev)
#         @timeit to "compiled_acc" begin
#                         total = compiled_acc(
#                             sampler.model.prior, sampler.model.decoder, model_cls,
#                             x01, m1, ε_dev, u_dev,
#                             sampler.ps.prior, sampler.st.prior,
#                             sampler.ps.decoder, sampler.st.decoder,
#                             ps_cls, st_cls, total,
#                             sm.output, sampler.model.ldim, true
#                         )
#         end
#         # @timeit to "total_acc" total_acc +=acc
#     end

#     return Array(total)[1] / n_batches
# end




##! NEW
struct CompiledAccLooped
    f::Any
    n_batches::Int
    batch_size::Int
end

function accuracy_sdp_core_looped(prior, decoder, cls_model, x01, m1, ps_prior, st_prior, ps_dec, st_dec, ps_cls, st_cls, y, ldim, binary, n_batches, batch_size)
    total = 0f0
    for _ in 1:n_batches
        ε = Reactant.Random.randn(Float32, ldim, batch_size)
        u = Reactant.Random.rand(Float32, 28, 28, 1, batch_size)
        acc = accuracy_sdp_core(prior, decoder, cls_model, x01, m1, ε, u, ps_prior, st_prior, ps_dec, st_dec, ps_cls, st_cls, y, ldim, binary)
        total += acc
    end
    return total / Float32(n_batches)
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
        1, ldim, true, n_batches, batch_size
    )
    CompiledAccLooped(f, n_batches, batch_size)
end

function accuracy_sdp_batched(ii::SBitSet, sm, sampler, cal::CompiledAccLooped, model_cls, ps_cls, st_cls)
    
    @timeit to "mask+move to gpu" begin
        mask = fill(false, length(sm.input))
        for i in ii; mask[i] = true; end
        dev = sampler.dev
        x01 = reshape(clamp.(Float32.(sm.input), 0f0, 1f0), 28, 28, 1, 1) |> dev
        m1  = reshape(Float32.(mask), 28, 28, 1, 1) |> dev
    end

    @timeit to "compiled_acc_looped" begin
        result = cal.f(
            sampler.model.prior, sampler.model.decoder, model_cls,
            x01, m1,
            sampler.ps.prior, sampler.st.prior,
            sampler.ps.decoder, sampler.st.decoder,
            ps_cls, st_cls,
            sm.output, sampler.model.ldim, true,
            cal.n_batches, cal.batch_size
        )
    end

    # @timeit to "gpu->cpu sync" begin
    #     result = Float32(result)
    # end
    # println(typeof(result))

    return result
end
"""
    FusedVAEACSDP(kernel::CompiledAccLooped, sampler::VAEACSampler, classifier::LuxClassifier, xₛ, y)
    FusedVAEACSDP(sampler, classifier, xₛ, y; n, batch_size)

The SDP of a VAEAC sampler with a Lux classifier, estimated by one compiled kernel that
samples, classifies and averages on the device. Estimates the same quantity as
`SampledSDP(sampler, classifier, xₛ, y, n)`. The kernel does not depend on `xₛ` or `y`, so
one kernel can be shared by the criteria of many images.
"""
struct FusedVAEACSDP{S<:VAEACSampler,C<:LuxClassifier,X} <: AbstractSDP
    kernel::CompiledAccLooped
    sampler::S
    classifier::C
    xₛ::X
    y::Int
end

function FusedVAEACSDP(sampler::VAEACSampler, cls::LuxClassifier, xₛ, y; n, batch_size)
    kernel = build_compiled_accuracy_looped(sampler, cls.model, cls.ps, cls.st, sampler.dev, n, batch_size)
    FusedVAEACSDP(kernel, sampler, cls, xₛ, y)
end

nfeatures(c::FusedVAEACSDP) = length(c.xₛ)

function sdp(c::FusedVAEACSDP, m)
    acc = accuracy_sdp_batched(m, (input = c.xₛ, output = c.y), c.sampler, c.kernel,
                               c.classifier.model, c.classifier.ps, c.classifier.st)
    @timeit to "gpu->cpu sync" Float64(Float32(acc))
end
