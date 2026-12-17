# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

ProbAbEx is a Julia research package for **probabilistic abductive explanations** of classifiers (MNIST). Given an input `xₛ` and a black-box classifier, it searches for a small set of features (pixels or superpixels) such that, with those features fixed and the rest resampled from a conditional model, the classifier keeps its prediction with probability ≥ `1 - ε` (the SDP).

## Running code

Julia is not on PATH on the cluster: `export PATH=/mnt/appl/software/Julia/1.11.7/bin:$PATH`.

```bash
julia --project=. test/runtests.jl              # CPU tests (toy problems + CNN on one image), ~1 min with load
```

### GPU

**Use an A100 (partition `amdgpufast`). The V100 nodes (`gpufast`) do not work**: the cuDNN bundled with Reactant_jll 0.0.264 fails on the VAEAC convolutions ("No valid config found" with autotuning, `CUDNN_STATUS_EXECUTION_FAILED` without it). The environment is in `scripts/gpu_env.sh`: `module load CUDA/12.9.1` (provides `libcublasLt.so.12`, which cuDNN loads and Reactant does not ship), the Julia PATH, and no `XLA_FLAGS`.

```bash
srun -p amdgpufast --gres=gpu:a100:1 --mem=48G --time=02:00:00 --pty bash -i
source scripts/gpu_env.sh
PAE_N_SAMPLES=500 julia --project=. test/gpu/runtests.jl   # fused kernel: labels, fused vs generic, RNG
julia --project=. experiments/search_mnist.jl               # explain one digit (pixels, pruning, superpixels)
```

In the experiments (`setup_mnist_vaeac.jl`), y is the CNN's **prediction** on the image (`predicted(i)`), not the dataset label. `sdp_criterion(i)` uses a fixed seed (common random numbers) during the search, and `verify_criterion(i)` re-estimates the result with 10,000 fresh samples (`PAE_VERIFY_SAMPLES`). Report both values.

The first run on the AMD nodes re-precompiles for that CPU (~5 min). Each script compiles its kernels (~1–2 min). `PAE_N_SAMPLES` / `PAE_BATCH_SIZE` set the samples per SDP estimate in `experiments/setup_mnist_vaeac.jl` (default 10000 / 1000). With 500 samples on an A100, one estimate takes ~6 ms.

### Other notes

- `experiments/` holds driver scripts (`##` cells, run from the repo root).
- `test/regression/`: `baseline_cpu.jls` holds outputs of the pre-refactor code. `record_cpu.jl` uses the old API, so it only runs on commit `a1c44a9` or earlier. `runtests.jl` checks the new code against the baseline.
- Use small sizes for runs: toy problems with n ≤ 30, ≤ 500 samples, `timeout` plus a memory cap. Search in first-solution mode only; the exhaustive mode grows factorially.

## Architecture (src/)

The layers only talk through the contracts in `core/interface.jl`:
- **Criterion** (`AbstractCriterion`): `criterion_value(c, mask) -> R`, lower is better. `nfeatures(c)`. Optionally `criterion_values(c, masks)` for batching.
- **Problem**: `ExplanationProblem(criterion, ε)`. A mask is valid iff `R ≤ ε`.
- **Heuristic** (`AbstractHeuristic`): `feature_scores(h, problem, mask, Add()|Remove(), candidates) -> Vector`. Lower is tried first.
- **Search** (`AbstractSearch`): implement `run_search(alg, problem; init)`; users call `search(alg, problem; init, verify = nothing) -> SearchResult` (`mask`, `valid`, `R`, `final_R`, `final_valid`, `solutions`, `n_evals`, `time`, `timed_out`). `verify` is a second criterion that re-estimates the returned mask after the search.
- Masks are `SBitSet{cld(n,64),UInt64}` (`empty_mask`, `full_mask`, `mask_from`).

Folders:
- `search/`: `ForwardSearch`, `BackwardSearch` and `BeamSearch` all take `heuristic` (any `AbstractHeuristic`), `time_limit`, `verbose` and `init`, and work on any problem, including `on_superpixels`. ForwardSearch `strategy = :bestfirst` (default, ported from the old `forward_search`) or `:greedy`. BackwardSearch `strategy = :greedy` (default: re-rank removals after each one), `:passes` (rank once per pass, repeat until nothing is removed) or `:dfs` (the original depth-first search, used for `results/mix_match_20261204_0036`); its result is subset-minimal. `BeamSearch(beam_width = 1)` equals greedy ForwardSearch. `FloatingSearch(; heuristic, period = 1, final_prune = false)` is SFFS: greedy forward steps, and after every `period` additions conditional removals (best-ranked removal accepted if valid, or if its R beats the best R of a visited mask of that size; the last-added feature is never removed); with `period = typemax(Int)` it equals greedy ForwardSearch. Forward then pruning is `search(BackwardSearch(), p; init = fwd.mask)`.
- `heuristics/`: `Blind(; seed)` (in `core/`) and `Lookahead(; floor)`, which scores `max(R(child) - floor, 0)`. With `floor = 1 - ϵ` it is the old `ShapleyHeuristic`.
- `superpixels/`: `grid_superpixels`, `lift`, `SuperpixelCriterion` and `on_superpixels(problem, superpixels)`. The search just sees fewer features.
- `criteria/sdp.jl`: `AbstractSDP` (`sdp(c, mask)`, R = 1 − SDP), `SampledSDP(model, classifier, xₛ, y, n)`, and `SampledEP` (expected probability).
- `models/`: conditional models with `condition(model, xₛ, mask)` / `sample_all(cond, n)`: `UniformDistribution` (±1 output), `BernoulliMixture`, `VAEACSampler` (+ `CompiledVAEACSampler`). `vaeac.jl` holds the model and its training. The type names must stay at the top level of `ProbAbEx`, because the `.jls` models are serialized with them.
- `adapters/`: the only place that knows the classifier is a Lux network. `LuxClassifier` / `load_classifier`. `vaeac_fused.jl` has the fused Reactant kernel (`build_compiled_accuracy_looped`) and `FusedVAEACSDP`, which samples, classifies and averages in one GPU call. The label and RNG state are traced arguments: plain `Int` arguments to a `@compile`d function become compile-time constants, and `randn` without an RNG argument uses a seed fixed at compile time. Each evaluation draws fresh samples; `seed = …, fixed_seed = true` makes R deterministic. `mnist_cnn.jl` trains the CNN.
- `data/mnist.jl`: binarization helpers. `data/celeba.jl`: CelebA loader. The data and cache live outside the repo in `CELEBA_DIR` (default `/mnt/personal/poludsof/data/celeba`). `experiments/build_celeba_cache.jl` (CPU SLURM job, ~3 min with 8 threads) writes `celeba_64x64.jls` there: `images` UInt8 64×64×3×202599 in (x, y, channel) order (centre 178×178 crop, area-averaged to 64×64), `attributes` 40×N Bool, `attribute_names`, `split` (0 train / 1 val / 2 test), `image_ids`. Read it with `load_celeba()`.

Pixel encoding still differs by model: VAEAC uses `{0,1}`, while Uniform and Bernoulli output `{-1,+1}`.

**Timing**: `PAE.to` (a `TimerOutput`) is used through `@timeit`. Use `reset_timer!(PAE.to)` and `show(PAE.to)`.

`legacy/` holds old and broken code that is not loaded: the old `Subset_minimal` API, the multi-layer `(I3,I2,I1)` code, Flux/CUDA scripts, MILP, beam search and CelebA. Don't build on it.

## Artifacts

- `models/*.jls`: `(model, ps, st)` with CPU parameters. `mnist_conv_model.jls` is the classifier and `small_new_vaeac.jls` is the VAEAC the experiments use.
- `results/`, `training_plots/`, `result_*`: outputs.
