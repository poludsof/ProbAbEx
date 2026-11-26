# Checks that a freshly recorded file equals the stored baseline, key by key.
#   julia --project=. test/regression/same_as_baseline.jl new.jls [baseline.jls]
include("common.jl")

new = deserialize(ARGS[1])
old = deserialize(length(ARGS) > 1 ? ARGS[2] : BASELINE_CPU)
bad = String[]
for k in sort(collect(keys(old)))
    ok = haskey(new, k) && isequal(new[k], old[k])
    ok || push!(bad, k)
    println(ok ? "  same    " : "  DIFFERS ", k)
end
isempty(bad) || error("$(length(bad)) entries differ from the baseline")
println("all $(length(old)) entries match")
