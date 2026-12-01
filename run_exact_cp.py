"""Experimental two-GPU Chai prediction using the reconstructed split Pairformer."""
import argparse
import shutil
from pathlib import Path
import torch
import torch.distributed as dist

from chai_cp.comm import CP
from chai_cp.exact_component import ExactTrunkComponent
from chai_cp.integrate import chai_trunk_replaced


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('fasta', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261130)
    parser.add_argument('--recycles', type=int, default=1)
    parser.add_argument('--diffusion-steps', type=int, default=1)
    parser.add_argument('--diffusion-samples', type=int, default=1,
                        help='Number of diffusion samples. Keep this at 1 for existing '
                             'benchmark runs; use 5 to match Chai-1 defaults.')
    parser.add_argument('--cpu-feature-embedding', action='store_true',
                        help='Run Chai\'s large feature/template embedding stage on CPU. '
                             'This avoids duplicating its peak GPU allocation on every CP rank.')
    parser.add_argument('--defer-post-trunk-modules', action='store_true',
                        help='Keep diffusion and confidence modules on CPU until the '
                             'distributed trunk releases its GPU memory.')
    args = parser.parse_args()

    cp = CP.from_env()
    device = torch.device('cuda', torch.cuda.current_device())
    state = torch.load(args.state, map_location='cpu', weights_only=True)
    component = ExactTrunkComponent(state, device, cp=cp)
    rank_output = args.output if cp.rank == 0 else args.output.parent / f'{args.output.name}_rank{cp.rank}'
    import chai_lab.chai1 as chai1
    if args.cpu_feature_embedding:
        # The feature embedder is invoked before the replacement trunk.  With
        # CP each rank otherwise creates the same large temporary pair tensor,
        # defeating the memory split before the trunk begins.  Its low-memory
        # path returns CPU tensors, which downstream exported modules move to
        # their assigned GPU one at a time.
        original_load_exported = chai1.load_exported

        class CPUFeatureEmbedding:
            def __init__(self, exported):
                self.exported = exported

            def forward(self, **kwargs):
                # chai1 normally supplies its global CUDA device here.  The
                # module and its input must agree, so override both rather
                # than merely loading the exported module on CPU.
                kwargs['move_to_device'] = torch.device('cpu')
                return self.exported.forward(**kwargs)

        def load_exported_cpu_feature_embedding(name, target_device):
            if name == 'feature_embedding.pt':
                return CPUFeatureEmbedding(
                    original_load_exported(name, torch.device('cpu'))
                )
            return original_load_exported(name, target_device)

        chai1.load_exported = load_exported_cpu_feature_embedding
    if args.defer_post_trunk_modules:
        # Chai loads all exported modules before entering the trunk.  In a
        # distributed run that leaves too little VRAM for the sharded pair
        # operations even though diffusion and confidence are unused until
        # later.  Delay their device transfer until their first forward call;
        # the stock runner deletes diffusion before confidence begins.
        previous_load_exported = chai1.load_exported

        class DeferredGPUExport:
            def __init__(self, exported, target_device):
                self.exported = exported
                self.target_device = target_device
                self.is_loaded = False

            def forward(self, *args, **kwargs):
                if not self.is_loaded:
                    self.exported.jit_module = self.exported.jit_module.to(self.target_device)
                    self.is_loaded = True
                return self.exported.forward(*args, **kwargs)

        def load_exported_deferred_post_trunk(name, target_device):
            if name in {'diffusion_module.pt', 'confidence_head.pt'}:
                return DeferredGPUExport(
                    previous_load_exported(name, torch.device('cpu')), target_device
                )
            return previous_load_exported(name, target_device)

        chai1.load_exported = load_exported_deferred_post_trunk
    with chai_trunk_replaced(component):
        result = chai1.run_inference(fasta_file=args.fasta, output_dir=rank_output,
                               num_trunk_recycles=args.recycles,
                               num_diffn_timesteps=args.diffusion_steps,
                               num_diffn_samples=args.diffusion_samples, seed=args.seed,
                               device=str(device), use_esm_embeddings=True)
    dist.barrier()
    if cp.rank == 0:
        print('best', result.sorted().cif_paths[0], flush=True)
    # After the rank-wide barrier all predictions are written.  NCCL's
    # explicit shutdown allocates CUDA memory, which can fail when the
    # long-input diffusion/confidence path has filled an A5000.  Let process
    # exit release the process group and GPU context instead.


if __name__ == '__main__':
    main()
