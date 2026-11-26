"""
    LuxClassifier(model, ps, st; input_size = (28, 28, 1))

Wraps a Lux network as a black-box classifier for the criteria: called on a batch with one
sample per column (flat or already shaped), it returns the class scores (classes × n).
"""
struct LuxClassifier{M,P,S,N}
    model::M
    ps::P
    st::S
    input_size::N
end

LuxClassifier(model, ps, st; input_size = (28, 28, 1)) = LuxClassifier(model, ps, st, input_size)

(c::LuxClassifier)(x) = first(c.model(reshape(x, c.input_size..., :), c.ps, c.st))

"""
    load_classifier(path, dev = identity; input_size = (28, 28, 1))

Loads a serialized `(model, ps, st)` and puts it in test mode on device `dev`.
"""
function load_classifier(path, dev = identity; input_size = (28, 28, 1))
    model, ps, st = deserialize(path)
    LuxClassifier(model, dev(ps), dev(Lux.testmode(st)); input_size)
end
