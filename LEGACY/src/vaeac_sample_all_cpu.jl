# Was in src/samplers/VAEAC_sampler.jl, but was always overwritten by the later
# `sample_all(r::ConditionedVAEAC, n)` definition, so it never ran.

function sample_all(r::ConditionedVAEAC, n::Integer; binary=true)
    # println("Sampling $n samples with VAEAC sampler...")
    xₛ = clamp.(r.xₛ, 0f0, 1f0)
    maskb = r.mask
    idim = length(xₛ)
    idim == 28*28 || error("VAEAC sampler expects idim = 784")

    x_img_cpu = reshape(xₛ, 28, 28)
    m2_cpu = reshape(Float32.(maskb), 28, 28)

    x01_d = reshape(xₛ, 28, 28, 1, 1) |> r.r.dev
    m_d   = reshape(Float32.(maskb), 28, 28, 1, 1) |> r.r.dev

    x01_B = x01_d .* ones(Float32, 1, 1, 1, n) |> r.r.dev
    m_B   = m_d   .* ones(Float32, 1, 1, 1, n) |> r.r.dev
    x_masked = x01_B .* m_B

    # prior_in = cat(x_masked, m_B, dims=3)
    e1 = reshape(Float32[1, 0], 1, 1, 2, 1) |> r.r.dev
    e2 = reshape(Float32[0, 1], 1, 1, 2, 1) |> r.r.dev

    prior_in = x_masked .* e1 .+ m_B .* e2
    prior_out, _ = Lux.apply(r.r.model.prior, prior_in, r.r.ps.prior, r.r.st.prior)

    ldim = r.r.model.ldim
    μp = @view prior_out[1:ldim, :]
    logσp = clamp.(@view(prior_out[ldim+1:end, :]), -5f0, 3f0)

    ε = (randn(Float32, size(μp))) #|> r.r.dev)
    z = μp .+ exp.(logσp) .* ε

    z_reshaped = reshape(z, 1, 1, ldim, n)
    z_tiled = repeat(z_reshaped, 28, 28, 1, 1)

    dec_in = cat(x_masked, m_B, z_tiled, dims=3)
    logits_spatial, _ = Lux.apply(r.r.model.decoder, dec_in, r.r.ps.decoder, r.r.st.decoder)

    probs = Lux.sigmoid.(logits_spatial)
    probs_cpu = reshape(Array(probs), 28, 28, n)

    gen = binary ? Float32.(rand(Float32, 28, 28, n) .< probs_cpu) : Float32.(probs_cpu)

    out = similar(gen)
    miss = 1f0 .- m2_cpu
    for k in 1:n
        out[:, :, k] .= x_img_cpu .* m2_cpu .+ gen[:, :, k] .* miss
    end
    out
end
