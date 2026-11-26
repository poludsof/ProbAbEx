# The old problem object: classifier, input, output and search space in one struct.
struct Subset_minimal{NN, I, O, ID}
    nn::NN
    input::I
    output::O
    dims::ID
end

Subset_minimal(nn, input, output) = Subset_minimal(nn, input, output, length(input))
Subset_minimal(nn, input) = Subset_minimal(nn, input, nn(input))
