# Notes

## Follow-up ideas
- [ ] add (μ or +) λ to the plots based on config.json
- [ ] explore 1+1 with 1/5 success rule (exogenous step size vs self-adaptation)
- [ ] remove redundant code
- [ ] make CMA more efficient (currently extremely slow)
- [ ] PCA / dimension reduction to improve performance?
- [x] Sobol sampling for population init (done, opt-in via --sobol-init)
- [ ] restarts / trust region (might be too much tweaking of the ES)
- [x] ablation script for full factorial over (+ vs ,), random/Sobol init,
      global/individual/correlated step sizes, intermediary/discrete position
      recombination and step-size recombination, copy/discrete angle
      recombination (implemented as `ablation.py` + `summarize_ablation.py`;
      μ/λ grid not included)
- add timer for runs
- add incremental run completion
- consider performance booster: Active CMA-ES (combined with Mirrored Orthogonal Sampling)?

## Performance summary — algorithm v3 (2026-12-07)
Fully vectorized (batched offspring generation, recombination, evaluation),
per-instance seeding, opt-in Sobol init, rotation loop optimized with
preallocated buffers. Results bitwise-stable: 12-case battery verified
identical before/after the optimization. Budget per run: 10000·d evaluations.

### Runtime per evaluation (µs/eval, F1 instance 1)
| mode       | d=2 | d=5 | d=20 | wall/run d20 |
|------------|-----|-----|------|--------------|
| global     | 2.2 | 2.3 | 3.1  | 0.6 s        |
| individual | 3.2 | 2.7 | 4.2  | 0.8 s        |
| correlated | 3.4 | 5.4 | 42.2 | 8.5 s        |

Correlated cost is dominated by the d(d−1)/2 sequential Givens rotations
(~66% of runtime at d=20) and is near the floor for this exact formulation;
further gains require changing the math itself (e.g. complex-arithmetic
trick, bitwise risk). Global/individual are at the evaluation+rng floor.

### Parallel scaling — diminishing returns (measured)
8 concurrent dim-20 correlated runs: 4 workers → ~1.4× aggregate, 8 workers
→ ~1.4× (no further gain). Reason: i7-1165G7 = 4 cores / 8 threads, 28 W
laptop package. Solo runs boost ~4+ GHz; sustained all-core load throttles
to ~1.2–1.5 GHz, so N concurrent runs each slow ~N× (4 runs took ~37 s each
vs 8.2 s solo). Throughput is power-limited, not scheduler-limited (no
cgroup quota, cpuset 0–7; HT siblings share core resources). Use
--workers 4 max; 24-config ablation ≈ 14–15 h wall on this machine.

## Performance summary — algorithm v4 (2026-12-07)
Givens rotation loop JIT-compiled with numba (`_givens_rotate_kernel`,
`cache=True`, fastmath OFF) — bitwise-identical to the v3 implementation
(rotation outputs, seeded offspring batches and a full 200k-eval F1 run all
match exactly; verified in tests/test_es.py against a pure-NumPy reference
copy). Parent sampling in the `global_recombination=False` branch replaced
argsort with O(1) integer draws (same uniform ordered-pair distribution,
different RNG stream — only affects that non-default branch). BLAS thread
env vars pinned to 1 before numpy import (insurance; no BLAS in the hot
path). `ALGORITHM_VERSION` bumped to 4 → new experiment folders.

Rotation call (d=20, batch 100), 8 interleaved rounds: old 2919 µs →
new 1322 µs = 2.2× (kernel alone 137 µs; remaining cost is np.cos/np.sin
of the (100,190) angle matrix + one copy). End-to-end d20 correlated F1
run: 7.43 s → 5.24 s (1.42×) in quiet conditions; throttle noise under
sustained load makes single end-to-end runs unreliable (3 repeats spanned
5.2–11.1 s). Global/individual modes are unaffected (no rotations) and
were already at the evaluation+RNG floor.

2026-12-13: Refactored for the assignment. `experiment_runner.py` now holds
all benchmark code (CLI, resumable folders, worker pool; run via
`.venv/bin/python experiment_runner.py`); `ES.py` is the self-contained
algorithm module; `config.py` unchanged (hashes/labels identical, folders
resumable). New `s4099699_s2358093_ES.py` = assignment entry point (class
with explicit hyperparameters, `s4099699_s2358093_ES()(problem)`, no setup,
returns None, default budget 10000·d, seed 42). The old broken template
stub was removed. `pseudocode.tex` holds high-level pseudocode for the
report (needs algorithm + algpseudocode packages). 43 tests pass.
