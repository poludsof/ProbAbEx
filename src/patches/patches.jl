# Patches are a layer on top of the search: a patched problem has one feature per patch and
# lifts patch masks to masks over the base features before calling the inner criterion.
# The search just sees a problem with fewer features.

# labels[i, j] = patch id of pixel (i, j) for a grid of block_h × block_w patches
function grid_superpixels(h=28, w=28, block_h=4, block_w=4)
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
    Patches(groups, nbase)

`groups[k]` are the base features (e.g. pixel indices) of patch `k`.
"""
struct Patches
    groups::Vector{Vector{Int}}
    nbase::Int
end

Patches(labels::Matrix{Int}) = Patches(first(build_sp_map(labels)), length(labels))

"""
    grid_patches(h, w, block_h, block_w)

Square grid of patches over an `h × w` image with column-major pixel indices.
"""
grid_patches(h = 28, w = 28, block_h = 4, block_w = 4) = Patches(grid_superpixels(h, w, block_h, block_w))

npatches(p::Patches) = length(p.groups)

"""
    lift(patches, patch_mask) -> mask over the base features
"""
lift(p::Patches, m) = foldl((acc, k) -> foldl(push, p.groups[k]; init = acc), m; init = empty_mask(p.nbase))

"""
    PatchedCriterion(inner, patches)

The criterion over patch masks: `R(patch_mask) = R_inner(lift(patches, patch_mask))`.
"""
struct PatchedCriterion{C<:AbstractCriterion} <: AbstractCriterion
    inner::C
    patches::Patches
end

nfeatures(c::PatchedCriterion) = npatches(c.patches)
criterion_value(c::PatchedCriterion, m) = criterion_value(c.inner, lift(c.patches, m))
criterion_values(c::PatchedCriterion, masks) = criterion_values(c.inner, [lift(c.patches, m) for m in masks])

"""
    on_patches(problem, patches)

The same problem with one feature per patch.
"""
on_patches(p::ExplanationProblem, patches::Patches) = ExplanationProblem(PatchedCriterion(p.criterion, patches), p.ε)
