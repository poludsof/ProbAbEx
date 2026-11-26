# Moved from src/adapters/vaeac_fused.jl: the non-looped compiled accuracy path.
# accuracy_sdp(ii, sm, …) called the kernel without the `total` argument that
# build_compiled_acc_step compiles it with, so this path did not run.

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
