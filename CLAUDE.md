# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

ProbAbEx is a Julia research package for **probabilistic abductive explanations** of black-box classifiers (MNIST; CelebA in progress). Given an input `xₛ`, it searches for a small set of features (pixels or superpixels) such that, with those features fixed and the rest resampled from a conditional model, the classifier keeps its prediction with probability ≥ `1 − ε` (the SDP, same-decision probability).

Work happens on branch `refactor/clean-structure` (pushed to `origin`). The user keeps some uncommitted changes in the working tree, e.g. `legacy/` renamed to `LEGACY/`, deleted PNGs, `experiments/search_mnist.jl`, `tests/subset_viz.jl`. Commit only your own files and never touch theirs.

## Running code

Julia is not on PATH on the cluster: `export PATH=/mnt/appl/software/Julia/1.11.7/bin:$PATH`.

```bash
julia --project=. test/runtests.jl     # CPU tests (toy problems, search matrix, CNN on one image, CelebA loader)
```

Run Julia as **SLURM jobs**, not on the login node: CPU work on `cpufast` with `--mem` (e.g. 16G) and a `timeout`. **Never use `ulimit -v`**: Reactant reserves a lot of virtual address space and fails with OutOfMemoryError under a virtual-memory cap. Keep test runs small: toy problems with n ≤ 30, ≤ 500 samples, first-solution mode (the exhaustive modes grow factorially).

### GPU

- **Only A100 (partition `amdgpufast`).** The V100 nodes (`gpufast`) do not work: the cuDNN bundled with Reactant_jll 0.0.264 fails on the VAEAC convolutions.
- Environment: `source scripts/gpu_env.sh`. It loads `module load CUDA/12.9.1` (provides `libcublasLt.so.12`, which cuDNN loads and Reactant does not ship), adds Julia to PATH and unsets `XLA_FLAGS`.
- **Precompile alone before any array job.** Never let two jobs compile into `~/.julia` at the same time. Concurrent compilation broke the cache twice: tasks crashed or timed out while loading packages, and a precompile job ended with 20 failed packages. Submit one precompile job (`using Pkg; Pkg.precompile(); import ProbAbEx, CairoMakie, Reactant, Lux, MLDatasets`) on an A100 node, because the AMD nodes need their own CPU cache (~6 min when alone). Make its script `exit` with Julia's status, so `--dependency=afterok:<precompile>` really waits for success. Make the array tasks depend on it, and the merge job on the tasks with `afterany`.
- Interactive: `srun -p amdgpufast --gres=gpu:a100:1 --mem=48G --time=02:00:00 --pty bash -i`, then `source scripts/gpu_env.sh`.
- `PAE_N_SAMPLES=500 julia --project=. test/gpu/runtests.jl` tests the fused kernel: labels, fused vs generic within 4σ, RNG.
- Speed: one VAEAC SDP estimate takes ~10.7 ms with 1000 samples on an A100 (~6 ms with 500).

### Experiment conventions (MNIST, `experiments/setup_mnist_vaeac.jl`)

- y is the CNN's **prediction** on the image (`predicted(i)`), not the dataset label.
- During the search the criterion uses a fixed seed (common random numbers): `sdp_criterion` / `vaeac_criterion`, seed 1. `verify_criterion` / `vaeac_verify` re-estimate the result with 10,000 fresh samples (seed 12345). Report both values (`sdp_search`, `sdp_final`, `final_valid`).
- Environment variables: `PAE_N_SAMPLES` / `PAE_BATCH_SIZE` / `PAE_VERIFY_SAMPLES` (samples), `PAE_BACKEND=cpu` (Reactant CPU backend for smoke tests), plus per-script `PAE_IMAGES`, `PAE_SPACES`, `PAE_TIME_LIMIT`, `PAE_RUN_DIR`, `PAE_SUMMARY_ONLY=1` (merge only).
- Scripts save each result (CSV row + `.jls`) right after its search, and draw figures only afterwards. A failed figure prints an error and the results stay intact.

Scripts in `experiments/`:
- `search_grid.jl` (overnight grid): searches × heuristics × spaces on random training images (seed 2026), per-image CSV/`.jls`, figures `figures/<search>/<heuristic>/img<k>_<space>_eps<ε>.png`, `results.csv`, `summary.{csv,md}`.
- `run_experiments.jl`: mix & match of scores (VAEAC, Uniform) × searches × spaces on test images.
- `search_mnist.jl`: one image, three phases (search, saved paths, plot).
- `plot_explanation.jl`: figures (image, mask over a greyed image, 6 conditional samples labelled with the CNN's digit, grey grid lines between pixels).
- `build_celeba_cache.jl`, `train_vaeac.jl`, `train_classifier.jl`.

## Architecture (src/)

The layers only talk through the contracts in `core/interface.jl`:
- **Criterion** (`AbstractCriterion`): `criterion_value(c, mask) -> R` (lower is better), `nfeatures(c)`, optionally `criterion_values(c, masks)`.
- **Problem**: `ExplanationProblem(criterion, ε)`. A mask is valid iff `R ≤ ε`.
- **Heuristic** (`AbstractHeuristic`): `feature_scores(h, problem, mask, Add()|Remove(), candidates) -> Vector`. Lower is tried first.
- **Search** (`AbstractSearch`): implement `run_search(alg, problem; init)`. Users call `search(alg, problem; init, verify = nothing) -> SearchResult` (`mask`, `valid`, `R`, `final_R`, `final_valid`, `solutions`, `n_evals`, `time`, `timed_out`). `verify` re-estimates the returned mask with another criterion.
- Masks are `SBitSet{cld(n,64),UInt64}` (`empty_mask`, `full_mask`, `mask_from`).

Every search takes any problem and any heuristic, uses only `feature_scores` / `criterion_values`, has `heuristic`, `time_limit` (checked before each step) and `verbose`, and accepts `init` in `search`. No special cases for heuristics or spaces.
- `ForwardSearch(; strategy = :bestfirst | :greedy)`. Best-first is the default, ported from the old `forward_search`. Greedy commits to the best-ranked addition.
- `BackwardSearch(; strategy = :greedy | :passes | :dfs)`, from `init` (the full mask by default). `:greedy` (default) re-ranks the removals after each one. `:passes` ranks once per pass and repeats until nothing is removed. `:dfs` is the original depth-first search, used for `results/mix_match_20261204_0036`. The result is subset-minimal.
- `BeamSearch(; beam_width = 5, branch_size, first_solution, …)`. `beam_width = 1` equals greedy ForwardSearch.
- `FloatingSearch(; period = 1, final_prune = false)` (SFFS). Greedy forward steps; after every `period` additions, conditional removals: the best-ranked removal, never the last-added feature, is accepted if it is valid or if its R beats the best R of a visited mask of that size. `best_R` only records masks the search visits. `period = typemax(Int)` equals greedy ForwardSearch.
- Heuristics: `Blind(; seed)` (random fixed order, depth-first in best-first search) and `Lookahead(; floor = 0)`, which scores `max(R(child) − floor, 0)`. Use `floor = 0` (plain Lookahead). `floor = 0.01` reproduces the old ShapleyHeuristic, which mix & match used.
- `superpixels/`: `grid_superpixels(h, w, bh, bw)`, `lift`, `SuperpixelCriterion` and `on_superpixels(problem, superpixels)`. The search just sees fewer features. `grid_superpixel_labels` gives the label matrix.

Other folders:
- `criteria/`: `AbstractSDP` (`sdp(c, mask)`, R = 1 − SDP), `SampledSDP(model, classifier, xₛ, y, n)`, `SampledEP`, `SeededCriterion(inner, seed)` (reseeds the global RNG before every evaluation), `predicted_label`.
- `models/`: conditional models with `condition(model, xₛ, mask)` / `sample_all(cond, n)`:
  - `UniformDistribution` (±1 output; the CNN needs a ±1 → {0,1} adapter)
  - `VAEACSampler` and `CompiledVAEACSampler`; `vaeac.jl` holds the model and its training
  - `BernoulliMixture` **does not work**: its `@jit` constructor traces CPU arrays element by element (out of memory); its CPU `condition` indexes GPU arrays element by element; `ext/ReactantExt.jl` lacks `using LinearAlgebra` (`tril`); and it samples ±1.
  - Type names must stay at the top level of `ProbAbEx`, because the `.jls` models are serialized with them.
- `adapters/`: the only place that knows the classifier is a Lux network: `LuxClassifier` / `load_classifier`. `vaeac_fused.jl` has `build_compiled_accuracy_looped` and `FusedVAEACSDP` (samples, classifies and averages in one GPU call). The label and RNG state are traced arguments: a plain `Int` passed to a `@compile`d function becomes a compile-time constant, and `randn` without an RNG uses a compile-time seed. `fixed_seed = true` makes R deterministic. The kernel is still MNIST-specific (28×28×1, binary sampling).
- `data/mnist.jl` (binarization) and `data/celeba.jl` (CelebA loader, see below).

**Timing**: `PAE.to` (a `TimerOutput`) through `@timeit`. Use `reset_timer!(PAE.to)` and `show(PAE.to)`.

`LEGACY/` (renamed from `legacy/` in the working tree) holds old, unloaded code: the old `Subset_minimal` API, multi-layer `(I3,I2,I1)` code, Flux/CUDA scripts, MILP, the old beam searches, and the 32×32 CelebA prototype. Don't build on it.

## Results

- `results/mix_match_20261204_0036/`: scores VAEAC/Uniform × searches × pixels/superpixels on test images 1–5 (pixels 1–2), ε = 0.1, Lookahead floor 0.01, backward `:dfs`. Includes `tables.md` / `tables.tex`.
- **`results/night_20261218/`** (overnight grid, `experiments/search_grid.jl` at commit `aa957e1`):
  - **Settings:** VAEAC; ForwardSearch(:bestfirst), BackwardSearch(:greedy) from the full mask, BeamSearch(3), FloatingSearch(1) × Blind(seed 1) / Lookahead() (floor 0); pixels (ε = 0.1, images 1–5) and 4×4 superpixels (ε = 0.1 and 0.05, images 1–20); random training images (seed 2026); 1000 samples in the search, 10,000 fresh for `sdp_final`; 360 s per search. 360 rows, all complete.
  - **Findings:**
    - On superpixels, Lookahead gives the smallest valid masks with every search: ~102–114 px at ε = 0.1 and ~118–138 px at ε = 0.05, 85–95% final-valid, ≤ 15 s. Floating + Lookahead is smallest (102 px).
    - Blind forward/beam/floating give huge masks (520–610 px). Backward greedy + Blind gives smaller ones (84–214 px) but only 20–60% final-valid.
    - All timeouts are pixel-space Lookahead runs: backward from the full mask removes only ~44 pixels in 360 s, because each step costs 784 evaluations. Their masks are small (14–31 px) but mostly invalid (0–20% final-valid).
    - ε = 0.05 makes the masks ~15–25% larger at about the same time.

## CelebA (in progress)

- Data and cache live outside the repo in `/mnt/personal/poludsof/data/celeba/` (`CELEBA_DIR`): `img_align_celeba/`, `list_attr_celeba.csv`, `list_eval_partition.csv`, the cache `celeba_64x64.jls` (2.3 GiB) and `preview_64x64.png`.
- `celeba_64x64.jls` (built by `experiments/build_celeba_cache.jl`, CPU job ~3 min with 8 threads; read with `load_celeba()`):
  - `images`: UInt8 64×64×3×202,599, (x, y, channel); centre 178×178 crop from 178×218, area-averaged to 64×64.
  - `attributes` (40×N Bool), `attribute_names`, `split` (0 train / 1 val / 2 test), `image_ids`.
- Decisions:
  - Attribute **Blond_Hair** (train 14.9%, val 15.4%, test 13.3% positive).
  - 178×178 crop → 64×64.
  - One feature = one pixel with all 3 channels: 4096 features, superpixels via `grid_superpixels(64, 64, b, b)`.
  - VAEAC with Gaussian output, sampling the decoder mean.
  - Baselines: uniform RGB noise and data marginal (pixels copied from random training images).

## Next steps

1. **Two-stage search:** search on superpixels first, then refine on pixels inside the chosen superpixels. Pixel-space Lookahead from scratch is too slow.
2. **CelebA step 2:** a Blond_Hair CNN classifier on the 64×64 cache (A100), saved to `models/`, with test accuracy reported. `LuxClassifier(…; input_size = (64, 64, 3))`.
3. **CelebA step 3:** an RGB VAEAC (convolutional, prior and decoder see the masked image and the mask, Gaussian output, new type name), then generalise the fused kernel to H×W×C with continuous output. Also the baseline samplers and RGB figures.

## Artifacts

- `models/*.jls`: `(model, ps, st)` with CPU parameters. `mnist_conv_model.jls` is the MNIST classifier, `small_new_vaeac.jls` the VAEAC the experiments use, and `milan_centers.jls` the unused BernoulliMixture centers.
- `results/`, `training_plots/`, `result_*`: outputs. SLURM job scripts and logs are kept outside the repo in `/mnt/personal/poludsof/pae_logs/`.
