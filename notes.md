# Notes

## Follow-up ideas
- [ ] add (μ or +) λ to the plots based on config.json
- [ ] explore 1+1 with 1/5 success rule (exogenous step size vs self-adaptation)
- [ ] remove redundant code
- [ ] make CMA more efficient (currently extremely slow)
- [ ] PCA / dimension reduction to improve performance?
- [x] Sobol sampling for population init (done, opt-in via --sobol-init)
- [ ] restarts / trust region (might be too much tweaking of the ES)
- [ ] .sh script for ablation study (+ vs ,, high/low μ/λ, ...)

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
