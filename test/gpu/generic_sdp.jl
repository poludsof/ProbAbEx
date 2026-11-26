# The generic SampledSDP path for comparison with FusedVAEACSDP: a compiled VAEAC sampler on
# the GPU, samples copied to the CPU, the CNN on the CPU. Needs setup_mnist_vaeac.jl first.
ldim = sampler.model.ldim
z4(sz...) = zeros(Float32, sz...) |> dev
compiled_sample = Reactant.@compile PAE.sample_all_core(
    sampler.model.prior, sampler.model.decoder, ldim,
    z4(28, 28, 1, N_SAMPLES), z4(28, 28, 1, N_SAMPLES), z4(ldim, N_SAMPLES), z4(28, 28, 1, N_SAMPLES),
    sampler.ps.prior, sampler.st.prior, sampler.ps.decoder, sampler.st.decoder, true)
cpu_cls = PAE.load_classifier(joinpath(MODELS, "mnist_conv_model.jls"))
generic_criterion(image_idx) = PAE.SampledSDP(PAE.CompiledVAEACSampler(sampler, compiled_sample),
                                              x -> cpu_cls(Array(x)), X_train[:, image_idx],
                                              y_train[image_idx], N_SAMPLES)

# 4σ of the difference of two independent estimates from n samples each
mc_tol(q1, q2, n) = 4 * sqrt(q1 * (1 - q1) / n + q2 * (1 - q2) / n) + 2 / n
