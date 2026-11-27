# Superpixels are a layer on top of the search: a superpixel problem has one feature per
# superpixel and lifts superpixel masks to masks over the base features before calling the
# inner criterion. The search just sees a problem with fewer features.

# labels[i, j] = superpixel id of pixel (i, j) for a grid of block_h × block_w superpixels
function grid_superpixel_labels(h=28, w=28, block_h=4, block_w=4)
    labels = zeros(Int, h, w)
    sp_id = 1
    for r in 1:block_h:h, c in 1:block_w:w
        for dr in 0:block_h-1, dc in 0:block_w-1
            rr, cc = r+dr, c+dc
            rr ≤ h && cc ≤ w && (labels[rr, cc] = sp_id)
        end
        sp_id += 1
    end
    return labels   # 28x28 Int matrix, values 1..n_sp
end

# Build the superpixel → pixel index map
function build_sp_map(labels::Matrix{Int})
    flat   = vec(labels)                          # 784-length
    n_sp   = maximum(flat)
    sp_map = [findall(==(k), flat) for k in 1:n_sp]   # sp_map[k] = pixel indices
    return sp_map, n_sp
end

"""
    Superpixels(groups, nbase)

`groups[k]` are the base features (e.g. pixel indices) of superpixel `k`.
"""
struct Superpixels
    groups::Vector{Vector{Int}}
    nbase::Int
end

Superpixels(labels::Matrix{Int}) = Superpixels(first(build_sp_map(labels)), length(labels))

"""
    grid_superpixels(h, w, block_h, block_w)

Square grid of superpixels over an `h × w` image with column-major pixel indices.
"""
grid_superpixels(h = 28, w = 28, block_h = 4, block_w = 4) =
    Superpixels(grid_superpixel_labels(h, w, block_h, block_w))

nsuperpixels(sp::Superpixels) = length(sp.groups)

"""
    lift(superpixels, superpixel_mask) -> mask over the base features
"""
lift(sp::Superpixels, m) = foldl((acc, k) -> foldl(push, sp.groups[k]; init = acc), m; init = empty_mask(sp.nbase))

"""
    SuperpixelCriterion(inner, superpixels)

The criterion over superpixel masks: `R(sp_mask) = R_inner(lift(superpixels, sp_mask))`.
"""
struct SuperpixelCriterion{C<:AbstractCriterion} <: AbstractCriterion
    inner::C
    superpixels::Superpixels
end

nfeatures(c::SuperpixelCriterion) = nsuperpixels(c.superpixels)
criterion_value(c::SuperpixelCriterion, m) = criterion_value(c.inner, lift(c.superpixels, m))
criterion_values(c::SuperpixelCriterion, masks) = criterion_values(c.inner, [lift(c.superpixels, m) for m in masks])

"""
    on_superpixels(problem, superpixels)

The same problem with one feature per superpixel.
"""
on_superpixels(p::ExplanationProblem, sp::Superpixels) = ExplanationProblem(SuperpixelCriterion(p.criterion, sp), p.ε)
