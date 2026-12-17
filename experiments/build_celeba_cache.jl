# Builds the CelebA cache (64×64 RGB UInt8 + 40 attributes + split) next to the data, and a
# preview PNG of 16 images (8 with Blond_Hair, 8 without). Reads CELEBA_DIR (see
# src/data/celeba.jl). Run as a CPU job, e.g.
#   sbatch -p cpufast --cpus-per-task=8 --mem=16G --time=00:30:00 \
#          --wrap "julia --project=. -t 8 experiments/build_celeba_cache.jl"
import ProbAbEx as PAE
using CairoMakie, Statistics

dir = PAE.celeba_dir()
out = PAE.celeba_cache_path(; dir)
println("building $out from $dir with $(Threads.nthreads()) threads"); flush(stdout)

t = @elapsed data = PAE.build_celeba_cache(; dir, out)
println("built in $(round(t, digits = 1)) s: images $(size(data.images)) $(eltype(data.images)), ",
        "file $(round(filesize(out) / 2^30, digits = 2)) GiB")

blond = data.attributes[findfirst(==("Blond_Hair"), data.attribute_names), :]
for (s, name) in ((0, "train"), (1, "val"), (2, "test"))
    in_split = data.split .== s
    println(rpad(name, 6), ": ", count(in_split), " images, ", count(blond .& in_split), " with Blond_Hair (",
            round(100 * mean(blond[in_split]), digits = 1), "%)")
end

# preview: the first 8 images with Blond_Hair and the first 8 without
preview = joinpath(dir, "preview_$(data.side)x$(data.side).png")
idx = vcat(findall(blond)[1:8], findall(.!blond)[1:8])
fig = Figure(size = (8 * 170, 2 * 200), backgroundcolor = :white)
for (k, n) in enumerate(idx)
    img = [RGBf((data.images[x, y, :, n] ./ 255)...) for x in 1:data.side, y in 1:data.side]
    ax = Axis(fig[(k - 1) ÷ 8 + 1, (k - 1) % 8 + 1]; title = "$n ($(data.image_ids[n]))\nBlond_Hair = $(blond[n])",
              aspect = DataAspect(), yreversed = true, titlesize = 12)
    hidedecorations!(ax); hidespines!(ax)
    image!(ax, 0 .. data.side, 0 .. data.side, img; interpolate = false)   # first index = x
end
save(preview, fig)
println("preview: $preview")
