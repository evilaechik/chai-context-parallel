# Experimental context-parallel Chai-1 inference

This project splits the quadratic pair representation in Chai-1 across CUDA
GPUs. It is meant to reduce per-GPU memory pressure for long protein complexes.
It uses the installed Chai feature embedding, diffusion, and confidence stages;
only the trunk is replaced during inference.

## Status

This is an experimental research prototype, not an official Chai release.

On a matched rerun of the 50 longest hybrid inputs that had previously
completed on one RTX A5000 (937–964 amino acids), all one-GPU and two-GPU jobs
completed successfully with the same seed and sampling settings.

The two-GPU path was also tested on three full-length hybrid inputs that had
previously failed in the stock one-GPU queue from A5000 memory pressure. All
three completed and wrote both CIF and Chai score outputs: Q13523 (1,007 aa),
Q9HCE1 (1,003 aa), and Q08379 (1,002 aa).

| Measure | Result |
| --- | ---: |
| ipTM Pearson correlation | 0.99987 |
| Mean two-GPU minus one-GPU ipTM | -0.000259 |
| Maximum absolute ipTM difference | 0.003664 |
| Median one-GPU wall time | 65 s |
| Median two-GPU wall time | 55 s |
| Median total GPU-time ratio | 1.67x |

The two-GPU route improved elapsed time for this panel, while consuming more
aggregate GPU time. Full results are in [`benchmarks/`](benchmarks/), including
the plot and the per-input table.

### Chai-recommended-settings benchmark

We also attempted 100 random, previously one-GPU-completable full-length
hybrid inputs using Chai's standard inference settings: three trunk recycles,
200 diffusion steps, and five diffusion samples with a fixed seed. The
two-GPU context-parallel path completed all 100. Stock one-GPU Chai completed
58 and exhausted the memory of an RTX A5000 for the remaining 42. The complete
attempt ledger is retained in `benchmarks/recommended_defaults_100_attempts.csv`.

For a compact score-comparison panel, we selected a fixed random subset of 50
of the 58 matched outputs (selection seed 20261201). This is not a replacement
for the complete ledger: it simply gives the recommended-settings benchmark the
same 50-pair reporting size as the original fast benchmark.

| Measure, recommended Chai settings | Result |
| --- | ---: |
| Stock / two-GPU completions | 58 / 100 |
| Reported matched subset | 50 |
| ipTM Pearson correlation | 0.99961 |
| Mean two-GPU minus one-GPU ipTM | -0.000619 |
| Maximum absolute ipTM difference | 0.015992 |
| Median one-GPU wall time | 310.5 s |
| Median two-GPU wall time | 168.0 s |
| Median total GPU-time ratio | 1.09x |

The selected 50-pair table and summary are in
`benchmarks/recommended_defaults_50_per_input.csv` and
`benchmarks/recommended_defaults_summary.tsv`.

## Important limitations

- The current memory-optimized path supports one trunk recycle.
- The long-input pathway is still experimental: its internal pair-representation
  parity needs tighter testing before structures from one-GPU-failing inputs are
  used as scientific results.
- Only CUDA/NCCL execution has been tested.

## Setup

Use a CUDA-enabled Python environment with Chai 0.6.1 installed. Install
Chai according to its official instructions, then install this repository next
to it or add this directory to `PYTHONPATH`.

```bash
pip install chai_lab==0.6.1
```

This repository intentionally excludes model weights and exported TorchScript
files. After Chai has downloaded its components, extract a local state file:

```bash
python scripts/extract_trunk_state.py --component trunk.pt --out dump/trunk --no-graph
```

## Run on two GPUs

```bash
CUDA_VISIBLE_DEVICES=0,1 \
  bash scripts/run_two_gpu.sh complex.fasta outputs/complex dump/trunk/state_dict.pt
```

The stock comparison should use the same input, seed, recycle count, diffusion
settings, and ESM embedding setting. For example:

```bash
CUDA_VISIBLE_DEVICES=0 chai-lab fold complex.fasta outputs/stock \
  --device cuda:0 --num-trunk-recycles 1 --num-diffn-timesteps 1 \
  --num-diffn-samples 1 --seed 20261130 --use-esm-embeddings
```

## Health check

Before a long run, test NCCL communication on the intended two GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 tests/nccl_smoke.py
```

## License and attribution

This repository is licensed under Apache-2.0. It depends on Chai-1 / chai_lab,
which is separately licensed by Chai Discovery under Apache-2.0. See
[`NOTICE`](NOTICE) for the boundary between this code and Chai's released model.

