# CelebA: the aligned 178×218 JPEGs, cropped and resized once into a cache file.
#
# Layout of the cached images: UInt8 array (x, y, channel, image) of size 64×64×3×N, the
# same (x, y) order as the MNIST features in this package; RGB channels; image n is
# image_ids[n] (000001.jpg, …) in the order of list_attr_celeba.csv.

"""
    celeba_dir()

Directory with `img_align_celeba/`, `list_attr_celeba.csv`, `list_eval_partition.csv` and
the cache file: the environment variable `CELEBA_DIR`, by default
`/mnt/personal/poludsof/data/celeba`.
"""
celeba_dir() = get(ENV, "CELEBA_DIR", "/mnt/personal/poludsof/data/celeba")

celeba_cache_path(; dir = celeba_dir(), side = 64) = joinpath(dir, "celeba_$(side)x$(side).jls")

const CELEBA_COUNT = 202_599

# rows of a CelebA csv: header and the (id, columns...) rows; the last line has no newline
function read_celeba_csv(path)
    lines = filter(!isempty, readlines(path))
    header = split(first(lines), ',')
    rows = [split(l, ',') for l in lines[2:end]]
    all(r -> length(r) == length(header), rows) || error("$path: rows with a wrong number of columns")
    header, rows
end

"""
    load_celeba_labels(dir = celeba_dir()) -> (; image_ids, attribute_names, attributes, split)

`attributes` is a 40×N `Matrix{Bool}` (the file's -1/+1), `split` a `Vector{Int8}`
(0 = train, 1 = val, 2 = test), both in the order of `image_ids`. Checks that both files
list the same images in the same order.
"""
function load_celeba_labels(dir = celeba_dir())
    attr_header, attr_rows = read_celeba_csv(joinpath(dir, "list_attr_celeba.csv"))
    part_header, part_rows = read_celeba_csv(joinpath(dir, "list_eval_partition.csv"))
    image_ids = String.(first.(attr_rows))
    image_ids == first.(part_rows) || error("list_attr_celeba.csv and list_eval_partition.csv list different images")
    values = [parse(Int, r[j]) for j in 2:length(attr_header), r in attr_rows]
    all(in((-1, 1)), values) || error("attributes other than -1/+1")
    split = Int8[parse(Int8, r[2]) for r in part_rows]
    all(in((0, 1, 2)), split) || error("partitions other than 0/1/2")
    (; image_ids, attribute_names = String.(attr_header[2:end]), attributes = values .== 1, split)
end

"""
    area_resize(img::AbstractMatrix{<:Real}, h, w) -> Matrix{Float32}

Resizes by area averaging: each output pixel is the mean of the input area it covers
(fractional overlaps weighted), the right filter for downsampling.
"""
function area_resize(img::AbstractMatrix{<:Real}, h::Integer, w::Integer)
    Wr, Wc = area_weights(size(img, 1), h), area_weights(size(img, 2), w)
    Wr * Float32.(img) * transpose(Wc)
end

# m×n matrix: row i averages the input cells covered by output cell i
function area_weights(n::Integer, m::Integer)
    W = zeros(Float32, m, n)
    s = n / m
    for i in 1:m, j in 1:n
        lo, hi = (i - 1) * s, i * s                  # output cell i in input coordinates
        W[i, j] = max(0.0, min(hi, j) - max(lo, j - 1)) / s
    end
    W
end

"""
    celeba_image(path; side = 64) -> Array{UInt8,3} of size side×side×3

Decodes one aligned CelebA JPEG (178 wide, 218 high), crops the centre 178×178 square,
resizes it to side×side by area averaging, and returns RGB in (x, y, channel) order.
"""
function celeba_image(path; side = 64)
    img = JpegTurbo.jpeg_decode(ColorTypes.RGB, path)          # rows = y, columns = x
    H, W = size(img)
    (H, W) == (218, 178) || error("$path: expected 218×178, got $H×$W")
    top = (H - W) ÷ 2
    crop = img[top+1:top+W, :]
    out = Array{UInt8,3}(undef, side, side, 3)
    for (c, f) in enumerate((ColorTypes.red, ColorTypes.green, ColorTypes.blue))
        small = area_resize(Float32.(f.(crop)), side, side)   # (y, x)
        out[:, :, c] .= round.(UInt8, clamp.(transpose(small) .* 255f0, 0f0, 255f0))
    end
    out
end

"""
    build_celeba_cache(; dir = celeba_dir(), out = celeba_cache_path(; dir, side), side = 64,
                         limit = nothing)

Builds the cache file `out`: a NamedTuple with `images` (UInt8, side×side×3×N),
`attributes` (40×N Bool), `attribute_names`, `split` (0/1/2), `image_ids`, `side`.
Checks that there are 202,599 images, each with attributes and a split. `limit` only
processes the first `limit` images (for tests). Decoding runs on `Threads.nthreads()`
threads. The file is written to a temporary name and renamed at the end.
"""
function build_celeba_cache(; dir = celeba_dir(), side = 64, out = celeba_cache_path(; dir, side), limit = nothing)
    labels = load_celeba_labels(dir)
    N = length(labels.image_ids)
    N == CELEBA_COUNT || error("expected $CELEBA_COUNT labelled images, found $N")
    files = Set(readdir(joinpath(dir, "img_align_celeba")))
    missing_files = setdiff(labels.image_ids, files)
    isempty(missing_files) || error("$(length(missing_files)) labelled images are missing, e.g. $(first(missing_files))")
    extra = setdiff(files, labels.image_ids)
    isempty(extra) || error("$(length(extra)) images without labels, e.g. $(first(extra))")

    n = something(limit, N)
    images = Array{UInt8,4}(undef, side, side, 3, n)
    Threads.@threads for k in 1:n
        images[:, :, :, k] = celeba_image(joinpath(dir, "img_align_celeba", labels.image_ids[k]); side)
    end
    data = (; images, attributes = labels.attributes[:, 1:n], attribute_names = labels.attribute_names,
            split = labels.split[1:n], image_ids = labels.image_ids[1:n], side)
    tmp = out * ".tmp"
    serialize(tmp, data)
    mv(tmp, out; force = true)
    data
end

"""
    load_celeba(; path = celeba_cache_path()) -> NamedTuple

The cache written by `build_celeba_cache` (see there for the fields).
"""
load_celeba(; path = celeba_cache_path()) = deserialize(path)
