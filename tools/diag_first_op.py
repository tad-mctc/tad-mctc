"""
Find the first aten op whose output differs between the first and the
second evaluation in a fresh process (throwaway diagnostic, not for main).

The first diagnostic run caught `vmap_stacked_lists_d3` off by ~1e-11 on
the first call in a fresh process only (Intel Xeon 6975P-C, AVX512, two
threads): one lane of the vmap (SiH4), identical for its four Si-H pairs,
while the second call in the same process was exact.

Driver mode (no arguments): start fresh children 4 at a time for
`DIAG_SECONDS`, print every hit. Child mode (`child <seed>`): evaluate the
probe twice under a dispatch mode that records every op's output, compare
the two traces op by op, and print one JSON line.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time


def child(seed: int) -> None:
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten

    import test.conftest  # noqa: F401  (seeds, deterministic algorithms)
    from test.test_ncoord import test_vmap_lists as vl
    from test.test_ncoord._variants import VARIANTS
    from tad_mctc.tree import stack

    model = VARIANTS["cn_d3"].call
    systems = vl._systems(torch.double)
    f, stacked = vl._mapped_cn(model, systems)
    numbers = torch.stack([s.numbers for s in systems])
    positions = torch.stack([s.positions for s in systems])
    nbls = vl._lists(model, systems)

    def describe(x):
        if isinstance(x, torch.Tensor):
            return f"{tuple(x.shape)}{str(x.dtype)[6:]}s{tuple(x.stride())}"
        return repr(x)[:40]

    class Trace(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.ops = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            flat, _ = tree_flatten(out)
            outs = [
                t.detach().clone() if isinstance(t, torch.Tensor) else t
                for t in flat
            ]
            args_flat, _ = tree_flatten((args, kwargs or {}))
            self.ops.append(
                (str(func), [describe(a) for a in args_flat], outs, args_flat)
            )
            return out

    def run():
        manual = torch.func.vmap(f)(numbers, positions, *stacked)
        out = torch.func.vmap(model, in_dims=0)(stack(systems), stack(nbls))
        return out, manual

    with Trace() as t1:
        o1, m1 = run()
    with Trace() as t2:
        o2, m2 = run()

    rec = {
        "seed": seed,
        "threads": torch.get_num_threads(),
        "capability": torch.backends.cpu.get_cpu_capability(),
        "out_vs_manual_1": (o1 - m1).abs().max().item(),
        "out_vs_manual_2": (o2 - m2).abs().max().item(),
        "out1_vs_out2": (o1 - o2).abs().max().item(),
        "manual1_vs_manual2": (m1 - m2).abs().max().item(),
        "n_ops": [len(t1.ops), len(t2.ops)],
    }
    # The first call also fills the table cache, so align the traces by op
    # signature and compare only matched ops, in order of the first trace.
    import difflib

    sig1 = [f"{op[0]}|{op[1]}" for op in t1.ops]
    sig2 = [f"{op[0]}|{op[1]}" for op in t2.ops]
    pairs = []
    for block in difflib.SequenceMatcher(None, sig1, sig2, autojunk=False) \
            .get_matching_blocks():
        pairs.extend(
            (block.a + d, block.b + d) for d in range(block.size)
        )
    rec["unmatched_first_call_ops"] = sorted(
        {t1.ops[i][0] for i in set(range(len(sig1))) - {a for a, _ in pairs}}
    )
    first = None
    for k, kb in pairs:
        name, args, outs1, a1 = t1.ops[k]
        outs2 = t2.ops[kb][2]
        for x, y in zip(outs1, outs2):
            if not isinstance(x, torch.Tensor):
                continue
            if x.shape != y.shape or not torch.equal(x, y):
                diff = (x.double() - y.double()).abs() if x.shape == y.shape \
                    and x.is_floating_point() else None
                first = {
                    "index": k,
                    "op": name,
                    "args": args,
                    "max_diff": None if diff is None else diff.max().item(),
                    "n_diff": None if diff is None else int((diff > 0).sum()),
                    "where": None if diff is None else
                    torch.nonzero(diff.reshape(diff.shape[0], -1).amax(-1)
                                  if diff.ndim > 1 else diff).flatten()
                    .tolist()[:40],
                    "out1": [repr(v) for v in x.flatten().tolist()[:64]],
                    "out2": [repr(v) for v in y.flatten().tolist()[:64]],
                    "inputs": [
                        [repr(v) for v in a.detach().flatten().tolist()[:64]]
                        for a in a1 if isinstance(a, torch.Tensor)
                    ][:4],
                    "previous_ops": [op[0] for op in t1.ops[max(0, k - 8):k]],
                }
                break
        if first is not None:
            break
    rec["first_divergent_op"] = first
    print(json.dumps(rec), flush=True)


def driver() -> int:
    seconds = float(os.environ.get("DIAG_SECONDS", "600"))
    env = {**os.environ}
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [os.getcwd(), os.environ.get("PYTHONPATH")])
    )
    end = time.monotonic() + seconds
    n = hits = 0
    while time.monotonic() < end:
        procs = [
            subprocess.Popen(
                [sys.executable, __file__, "child", str(n + k)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for k in range(4)
        ]
        for p in procs:
            out, err = p.communicate()
            n += 1
            if p.returncode != 0:
                print(f"child exit {p.returncode}:\n{err[-2000:]}")
                continue
            rec = json.loads(out.strip().splitlines()[-1])
            if rec["first_divergent_op"] is not None or max(
                rec["out_vs_manual_1"], rec["out1_vs_out2"],
                rec["manual1_vs_manual2"],
            ) > 0.0:
                hits += 1
                print(json.dumps(rec, indent=1), flush=True)
    print(f"{n} fresh processes, {hits} with a divergence")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        child(int(sys.argv[2]))
    else:
        sys.exit(driver())
