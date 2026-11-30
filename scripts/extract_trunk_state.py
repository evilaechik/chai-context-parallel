"""
Dump everything needed to reconcile the eager trunk with Chai-1's exported trunk.pt.

  python tools/extract_torchscript.py --component trunk.pt --out dump/trunk --crop 256

Writes:
  params.tsv           name, shape, dtype for every parameter/buffer
  tree.txt             module hierarchy with per-module parameter counts
  methods.txt          exported forward_<crop> methods (crop sizes the export supports)
  code/<module>.py     TorchScript .code for every submodule that has one
  forward_<crop>.code  top-level code of forward_<crop>
  forward_<crop>.graph inlined graph (big, but shows every op in order)
  state_dict.pt        plain tensors, loadable without TorchScript
"""
import argparse
import os
from collections import defaultdict
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--component", default="trunk.pt")
    ap.add_argument("--path", default=None, help="explicit path; default uses chai_lab's download location")
    ap.add_argument("--out", required=True)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--no-graph", action="store_true")
    a = ap.parse_args()

    if a.path:
        path = Path(a.path)
    else:
        from chai_lab.utils.paths import chai1_component
        path = chai1_component(a.component)  # downloads if missing
    out = Path(a.out)
    (out / "code").mkdir(parents=True, exist_ok=True)

    m = torch.jit.load(str(path), map_location="cpu")
    print(f"loaded {path}")

    sd = m.state_dict()
    with open(out / "params.tsv", "w") as f:
        for k, v in sd.items():
            f.write(f"{k}\t{tuple(v.shape)}\t{v.dtype}\n")
    torch.save({k: v.clone() for k, v in sd.items()}, out / "state_dict.pt")
    print(f"{len(sd)} tensors, {sum(v.numel() for v in sd.values())/1e6:.1f}M elements")

    counts = defaultdict(int)
    for k, v in sd.items():
        parts = k.split(".")
        for i in range(1, len(parts)):
            counts[".".join(parts[:i])] += v.numel()
    with open(out / "tree.txt", "w") as f:
        for name, _ in m.named_modules():
            depth = name.count(".") + (1 if name else 0)
            f.write(f"{'  ' * depth}{name or '<root>'}  [{counts.get(name, 0):,}]\n")

    methods = sorted({n for n in dir(m) if n.startswith("forward_")})
    (out / "methods.txt").write_text("\n".join(methods) + "\n")
    print("exported methods:", methods)

    for name, sub in m.named_modules():
        try:
            code = sub.code
        except Exception:
            continue
        if code:
            (out / "code" / f"{name or 'root'}.py").write_text(code)

    meth = f"forward_{a.crop}"
    if hasattr(m, meth):
        fn = getattr(m, meth)
        try:
            (out / f"{meth}.code").write_text(fn.code)
        except Exception as e:
            print("no .code for", meth, e)
        if not a.no_graph:
            try:
                g = fn.graph.copy()
                torch._C._jit_pass_inline(g)
                (out / f"{meth}.graph").write_text(str(g))
            except Exception as e:
                print("graph dump failed:", e)
    print(f"done -> {out}  (start with tree.txt and {meth}.code)")


if __name__ == "__main__":
    main()
