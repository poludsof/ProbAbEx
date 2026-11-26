# sdp_score and ep_score now live in criteria/sdp.jl

# criterium_sdp(model, img, y, ii::Nothing, sampler::Nothing, num_samples) = 1

function criterium_sdp(model, xₛ, y, ii, sampler, num_samples)
    r = condition(sampler, xₛ, ii)
    xx = sample_all(r, num_samples)
    sdp_score(model(xx), y)
end


function criterium_ep(model, xₛ, y, ii, sampler, num_samples)
    r = condition(sampler, xₛ, ii)
    xx = sample_all(r, num_samples)
    ep_score(model(xx), y)
end

criterium_sdp(model, img, y, ii::Nothing, sampler, num_samples) = 1
