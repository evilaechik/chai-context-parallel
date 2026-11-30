# Experimental context-parallel Chai-1 inference

This project splits the quadratic pair representation in Chai-1 across CUDA
GPUs. It is meant to reduce per-GPU memory pressure for long protein complexes.
It uses the installed Chai feature embedding, diffusion, and confidence stages;
only the trunk is replaced during inference.

## Status

This is an experimental research prototype, not an official Chai release.

On a matched rerun of the 100 longest hybrid inputs that had previously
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

