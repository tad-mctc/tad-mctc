"""
Positive control, two candidate fixes and two narrowed triggers for the
first-call MKL VML accuracy loss (throwaway diagnostic, not for main).

`torch.sqrt` alone as the first op of a fresh process did not reproduce
it, while the tad-mctc probe did (Intel Xeon runners only). Variants, run
round-robin in fresh processes:

- A `probe`: the failing tad-mctc probe (vmap over stacked lists, cn_d3),
  as is. The positive control.
- B `probe_cbwr`: A with `MKL_CBWR=COMPATIBLE`.
- C `probe_warmup`: A after one single-threaded call of sqrt, exp, erf
  and log on a float64 tensor, before anything else.
- D `bmm_sqrt`: pure PyTorch, one float64 `baddbmm` (MKL BLAS) first, then
  `torch.sqrt` of a (2, 4096) float64 tensor.
- E `import_sqrt`: pure PyTorch `torch.sqrt` as in D, after importing
  tad_mctc and the test conftest (no BLAS call).

Driver mode (no arguments): run for `DIAG_SECONDS`, print every hit and a
tally. Child mode (`child <variant>`): one JSON line.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time

VARIANTS = ["probe", "probe_cbwr", "probe_warmup", "bmm_sqrt", "import_sqrt"]


def _warmup() -> None:
    import torch

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    w = torch.linspace(0.5, 2.0, 8192, dtype=torch.double)
    torch.sqrt(w), torch.exp(w), torch.erf(w), torch.log(w)
    torch.set_num_threads(threads)


def _probe() -> dict:
    import torch

    import test.conftest  # noqa: F401  (seeds, deterministic algorithms)
    from test.test_ncoord import test_vmap_lists as vl
    from test.test_ncoord._variants import VARIANTS as CN
    from tad_mctc.tree import stack

    model = CN["cn_d3"].call
    systems = vl._systems(torch.double)
    f, stacked = vl._mapped_cn(model, systems)
    numbers = torch.stack([s.numbers for s in systems])
    positions = torch.stack([s.positions for s in systems])
    nbls = vl._lists(model, systems)

    def run():
        manual = torch.func.vmap(f)(numbers, positions, *stacked)
        out = torch.func.vmap(model, in_dims=0)(stack(systems), stack(nbls))
        return out, manual

    o1, m1 = run()
    o2, m2 = run()
    return {
        "out_vs_manual_1": (o1 - m1).abs().max().item(),
        "out_vs_manual_2": (o2 - m2).abs().max().item(),
        "out1_vs_out2": (o1 - o2).abs().max().item(),
        "manual1_vs_manual2": (m1 - m2).abs().max().item(),
        "per_atom_manual1_minus_manual2": [
            repr(v) for v in (m1 - m2).flatten().tolist()
        ],
    }


def _sqrt_first() -> dict:
    import torch

    x = torch.linspace(1.0, 200.0, 8192, dtype=torch.double)
    ref = torch.tensor([math.sqrt(v) for v in x.tolist()], dtype=torch.double)
    x, ref = x.reshape(2, 4096), ref.reshape(2, 4096)
    y1 = torch.sqrt(x)
    y2 = torch.sqrt(x)
    return {
        "rel_err_first_per_row": ((y1 - ref).abs() / ref).amax(-1).tolist(),
        "first_vs_second": (y1 - y2).abs().max().item(),
    }


def child(variant: str) -> None:
    import torch

    if variant == "probe_warmup":
        _warmup()
    if variant.startswith("probe"):
        rec = _probe()
        hit = max(
            rec["out_vs_manual_1"],
            rec["out_vs_manual_2"],
            rec["out1_vs_out2"],
            rec["manual1_vs_manual2"],
        ) > 0.0
    else:
        if variant == "bmm_sqrt":
            a = torch.linspace(-1.0, 1.0, 4 * 32 * 3, dtype=torch.double)
            a = a.reshape(4, 32, 3)
            torch.baddbmm(torch.zeros(4, 32, 32, dtype=torch.double), a,
                          a.transpose(1, 2))
        else:
            import tad_mctc  # noqa: F401
            import test.conftest  # noqa: F401
        rec = _sqrt_first()
        hit = rec["first_vs_second"] > 0.0 or max(
            rec["rel_err_first_per_row"]
        ) > 1e-15
    rec.update(
        variant=variant,
        threads=torch.get_num_threads(),
        cbwr=os.environ.get("MKL_CBWR"),
        hit=hit,
    )
    print(json.dumps(rec), flush=True)


def driver() -> int:
    seconds = float(os.environ.get("DIAG_SECONDS", "1200"))
    base = {**os.environ}
    base["PYTHONPATH"] = os.pathsep.join(
        filter(None, [os.getcwd(), os.environ.get("PYTHONPATH")])
    )
    end = time.monotonic() + seconds
    tally = {v: [0, 0] for v in VARIANTS}
    n = 0
    while time.monotonic() < end:
        batch = [VARIANTS[(n + k) % len(VARIANTS)] for k in range(4)]
        procs = []
        for variant in batch:
            env = dict(base)
            if variant == "probe_cbwr":
                env["MKL_CBWR"] = "COMPATIBLE"
            procs.append(
                subprocess.Popen(
                    [sys.executable, __file__, "child", variant],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        for variant, p in zip(batch, procs):
            out, err = p.communicate()
            n += 1
            if p.returncode != 0:
                print(f"child {variant} exit {p.returncode}:\n{err[-2000:]}")
                continue
            rec = json.loads(out.strip().splitlines()[-1])
            tally[variant][0] += 1
            if rec["hit"]:
                tally[variant][1] += 1
                print(json.dumps(rec), flush=True)
    print("\n==== tally: variant processes hits ====")
    for variant, (count, hits) in tally.items():
        print(f"{variant:12s} {count:6d} {hits:4d}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        child(sys.argv[2])
    else:
        sys.exit(driver())
