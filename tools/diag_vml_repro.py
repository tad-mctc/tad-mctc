"""
Pure-PyTorch reproducer for a first-call accuracy loss in MKL VML
(throwaway diagnostic, not for main).

On Intel Xeon runners, the first `torch.sqrt` of a float64 tensor in a
fresh process sometimes returned one thread's chunk ~1e-11 relative off;
the second call was exact. No tad-mctc code is involved here.

Driver mode (no arguments): start fresh children 4 at a time for
`DIAG_SECONDS`, cycling through the variants below, and print every hit
and a per-variant tally. Child mode (`child <variant>`): run one variant
and print one JSON line.

Variants:
- `sqrt`, `exp`, `erf`: that function is the first op of the process.
- `sqrt_cbwr`: as `sqrt`, with `MKL_CBWR=COMPATIBLE` in the environment.
- `sqrt_warmup`: as `sqrt`, after one single-threaded call of each VML
  function (sqrt, exp, erf) on a small tensor.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time

VARIANTS = ["sqrt", "exp", "erf", "sqrt_cbwr", "sqrt_warmup"]


def child(variant: str) -> None:
    import torch

    func = variant.split("_")[0]
    if variant.endswith("_warmup"):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        w = torch.linspace(0.5, 2.0, 8192, dtype=torch.double)
        torch.sqrt(w), torch.exp(w), torch.erf(w)
        torch.set_num_threads(threads)

    if func == "sqrt":
        x = torch.linspace(1.0, 200.0, 8192, dtype=torch.double)
        exact = [math.sqrt(v) for v in x.tolist()]
        op = torch.sqrt
    elif func == "exp":
        x = torch.linspace(-20.0, 5.0, 8192, dtype=torch.double)
        exact = [math.exp(v) for v in x.tolist()]
        op = torch.exp
    else:
        x = torch.linspace(-3.0, 3.0, 8192, dtype=torch.double)
        exact = [math.erf(v) for v in x.tolist()]
        op = torch.erf
    x = x.reshape(2, 4096)

    y1 = op(x)
    y2 = op(x)
    ref = torch.tensor(exact, dtype=torch.double).reshape(2, 4096)
    rel1 = ((y1 - ref).abs() / ref.abs().clamp_min(1e-300))
    rel2 = ((y2 - ref).abs() / ref.abs().clamp_min(1e-300))
    rec = {
        "variant": variant,
        "threads": torch.get_num_threads(),
        "cbwr": os.environ.get("MKL_CBWR"),
        "rel_err_first_per_row": rel1.amax(-1).tolist(),
        "rel_err_second_per_row": rel2.amax(-1).tolist(),
        "first_vs_second": (y1 - y2).abs().max().item(),
    }
    if rec["first_vs_second"] > 0.0 or rel1.max().item() > 1e-15:
        rows = torch.nonzero(rel1.amax(-1) > 1e-15).flatten().tolist()
        rec["rows_off"] = rows
        rec["n_off_per_row"] = (rel1 > 1e-15).sum(-1).tolist()
        rec["sample"] = [
            [repr(a), repr(b), repr(c)]
            for a, b, c in zip(
                x.flatten().tolist()[::1024],
                y1.flatten().tolist()[::1024],
                ref.flatten().tolist()[::1024],
            )
        ]
    print(json.dumps(rec), flush=True)


def driver() -> int:
    seconds = float(os.environ.get("DIAG_SECONDS", "1200"))
    end = time.monotonic() + seconds
    tally = {v: [0, 0] for v in VARIANTS}  # processes, hits
    n = 0
    while time.monotonic() < end:
        batch = [VARIANTS[(n + k) % len(VARIANTS)] for k in range(4)]
        procs = []
        for variant in batch:
            env = {**os.environ}
            if variant.endswith("_cbwr"):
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
            if rec["first_vs_second"] > 0.0 or max(
                rec["rel_err_first_per_row"]
            ) > 1e-15:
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
