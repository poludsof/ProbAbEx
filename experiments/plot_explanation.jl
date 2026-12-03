# Figures of found explanations: the image, the mask over it, and VAEAC samples conditioned on
# the mask (what the classifier sees). Runs on the CPU and writes PNGs (CairoMakie, no display).
#   include("experiments/plot_explanation.jl")
#   vaeac = load_vaeac_cpu("models/small_new_vaeac.jls")
#   plot_explanation("fig.png", x, mask_vector; vaeac, classifier = cls_cpu, title = "...")
import ProbAbEx as PAE
using CairoMakie, Lux, Random, Serialization

"""
    load_vaeac_cpu(path)

The VAEAC `(model, ps, st)` on the CPU in test mode, for drawing samples with `vaeac_samples`.
"""
function load_vaeac_cpu(path)
    model, ps, st = deserialize(path)
    (; model, ps, st = Lux.testmode(st))
end

"""
    vaeac_samples(vaeac, x, mask, n; rng) -> 28×28×1×n

Binary samples from the VAEAC conditioned on the pixels where `mask` is true; those pixels
equal `x`. Uses `sample_all_core`, the same sampling as the SDP estimates.
"""
function vaeac_samples(vaeac, x, mask, n; rng = Random.default_rng())
    (; model, ps, st) = vaeac
    x01_B = repeat(reshape(clamp.(Float32.(x), 0f0, 1f0), 28, 28, 1, 1), 1, 1, 1, n)
    m_B = repeat(reshape(Float32.(mask), 28, 28, 1, 1), 1, 1, 1, n)
    ε = randn(rng, Float32, model.ldim, n)
    u = rand(rng, Float32, 28, 28, 1, n)
    PAE.sample_all_core(model.prior, model.decoder, model.ldim, x01_B, m_B, ε, u,
                        ps.prior, st.prior, ps.decoder, st.decoder, true)
end

# Pixel colors for the mask panel, adapted from create_overlay_image_to_file in
# tests/subset_viz.jl: kept ink red, kept background dark red; pixels outside the mask are
# shown greyed out (low contrast).
function mask_overlay(x, mask)
    img = Matrix{RGBf}(undef, 28, 28)
    for j in 1:28, i in 1:28
        k = (j - 1) * 28 + i
        img[i, j] = mask[k] ? (x[k] > 0.5 ? RGBf(1, 0, 0) : RGBf(0.3, 0, 0)) :
                    (v = 0.35f0 + 0.3f0 * Float32(x[k]); RGBf(v, v, v))
    end
    img
end

gray_image(x) = (v = reshape(Float32.(x), 28, 28); [RGBf(p, p, p) for p in v])

function image_panel!(pos, img, title)
    ax = Axis(pos; title, aspect = DataAspect(), yreversed = true, titlesize = 13)
    hidedecorations!(ax); hidespines!(ax)
    image!(ax, 0 .. 28, 0 .. 28, img; interpolate = false)   # first index = x, as in MNIST features
    # grid lines between the pixels, as in style_axis! in experiments/vaeac_sampling.jl
    for k in 0:28
        hlines!(ax, k; color = :gray20, linewidth = 0.5)
        vlines!(ax, k; color = :gray20, linewidth = 0.5)
    end
    ax
end

"""
    plot_explanation(path, x, mask; vaeac, classifier = nothing, n_samples = 6, title, rng,
                     samples_fn = nothing)

Saves one figure to `path`: the image `x` (784 pixels in {0,1}), the mask (a length-784
Bool vector), and `n_samples` samples conditioned on the mask: from the VAEAC, or from
`samples_fn(x, mask, n; rng) -> 28×28×1×n` in {0,1} for another model. With a `classifier`
(black box: batch → class scores) each sample is labeled with its predicted digit.
"""
function plot_explanation(path, x, mask; vaeac, classifier = nothing, n_samples = 6, title = "",
                          rng = MersenneTwister(0), samples_fn = nothing)
    samples = samples_fn === nothing ? vaeac_samples(vaeac, x, mask, n_samples; rng) :
                                       samples_fn(x, mask, n_samples; rng)
    # predicted digit (classes are 1..10 for digits 0..9)
    preds = classifier === nothing ? nothing : vec(map(c -> c[1] - 1, argmax(classifier(samples); dims = 1)))

    fig = Figure(size = (170 * (n_samples + 2), 260), backgroundcolor = :white)
    image_panel!(fig[1, 1], gray_image(x), "image")
    image_panel!(fig[1, 2], mask_overlay(x, mask), "mask ($(count(mask)) px)")
    for s in 1:n_samples
        t = preds === nothing ? "sample $s" : "sample $s → $(preds[s])"
        image_panel!(fig[1, s + 2], gray_image(samples[:, :, 1, s]), t)
    end
    Label(fig[0, :], title; fontsize = 15, font = :bold)
    mkpath(dirname(path))
    save(path, fig)
    path
end

"""
    plot_search_result(dir, name, image_idx, x, predicted, r::SearchResult; superpixels = nothing,
                       vaeac, classifier = nothing, stamp = "", filename = nothing,
                       samples_fn = nothing) -> path

Saves `dir/img<image_idx>_<name>[_<stamp>].png` (or `dir/filename`) for a search result; the
sample panels come from the VAEAC or `samples_fn` (see `plot_explanation`). The title has the
image index, the predicted digit (`predicted` is the class, 1..10), the mask size, and the
SDP during the search and of the final re-estimate. For a search over `superpixels` the mask is
lifted to pixels.
"""
function plot_search_result(dir, name, image_idx, x, predicted, r; superpixels = nothing, vaeac,
                            classifier = nothing, stamp = "", filename = nothing, samples_fn = nothing)
    px = superpixels === nothing ? r.mask : PAE.lift(superpixels, r.mask)
    mask = falses(length(x))
    foreach(i -> mask[i] = true, px)
    size_str = superpixels === nothing ? "$(length(px)) px" : "$(length(r.mask)) superpixels ($(length(px)) px)"
    status = r.valid ? "" : r.timed_out ? " (timed out, not valid)" : " (not valid)"
    sdp(R) = isnan(R) ? "–" : string(round(1 - R, digits = 3))
    title = "image $image_idx | predicted digit $(predicted - 1) | $name: $size_str$status | " *
            "SDP search $(sdp(r.R)) | final $(sdp(r.final_R))"
    file = something(filename, "img$(image_idx)_$name" * (isempty(stamp) ? "" : "_$stamp") * ".png")
    plot_explanation(joinpath(dir, file), x, mask; vaeac, classifier, title, samples_fn)
end

"""
    try_plot_search_result(args...; kwargs...) -> path or nothing

`plot_search_result` that prints the error instead of throwing, so a failed figure does not
end a run.
"""
function try_plot_search_result(args...; kwargs...)
    try
        path = plot_search_result(args...; kwargs...)
        println("saved figure: ", path)
        path
    catch e
        println("plotting failed: ", sprint(showerror, e, catch_backtrace()))
        nothing
    end
end
