function ep_score(logits, y::Integer)
    logŷ = softmax(logits)
    mean(logŷ[y,:])
end

function sdp_score(logits, y::Integer)
    ŷ =  onecold(logits)
    sum(==(y), ŷ) / length(ŷ)
end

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
