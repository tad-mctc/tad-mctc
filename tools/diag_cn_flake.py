"""
Diagnostic for the rare CN mismatches on CI (throwaway, not for main).

Seen on CI only, mostly as the first test on an xdist worker: a periodic
or batched CN off by 1e-11..5e-10 from the Fortran reference, or `vmap`
off from a loop by more than 1e-12. Never reproduced locally.

Driver mode (no arguments): per round, start 4 fresh child processes at
once (like `pytest -n 4`), each running every probe in a random order,
twice. Repeated for a few environment variants. Prints a summary and every
deviation above `THRESHOLD` with full-precision values.

Child mode (`child <seed>`): run the probes, print one JSON line each.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time

THRESHOLD = 1e-13

VARIANTS_ENV = {
    "default": {},
    "avx2": {"ATEN_CPU_CAPABILITY": "avx2"},
    "omp1": {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
}


def _probes():
    from test.test_ncoord import test_vmap_lists as vl
    from test.test_ncoord._paths import (
        bind_dense,
        bind_precomputed,
        bind_sparse,
    )
    from test.test_ncoord._variants import VARIANTS
    from test.test_ncoord.test_reference import _ref
    from test.utils import load_batch, load_structure

    import torch

    from tad_mctc.batch import pack
    from tad_mctc.tree import stack

    dd = {"device": torch.device("cpu"), "dtype": torch.double}

    def against_ref(bind, src, var):
        def probe():
            v = VARIANTS[var]
            s = load_structure(*src, dd)
            return bind(v.call, s)(s) - _ref(src, v.ref_key, dd)

        return probe

    def batch_against_ref(bind, pair, var):
        def probe():
            v = VARIANTS[var]
            s = load_batch(pair, dd)
            ref = pack([_ref(src, v.ref_key, dd) for src in pair])
            return bind(v.call, s)(s) - ref

        return probe

    def vmap_lattices():
        s = load_structure("other", "periodic_one_atom", dd)
        cn = bind_sparse(VARIANTS["cn_d3"].call, s)

        def f(lattice):
            return cn(s.replace(lattice=lattice))

        batch = torch.stack([s.lattice * x for x in (1.0, 1.01, 1.02)])
        return torch.func.vmap(f)(batch) - torch.stack([f(x) for x in batch])

    def vmap_stacked_lists():
        model = VARIANTS["cn_d3"].call
        systems = vl._systems(torch.double)
        f, stacked = vl._mapped_cn(model, systems)
        numbers = torch.stack([s.numbers for s in systems])
        positions = torch.stack([s.positions for s in systems])
        manual = torch.func.vmap(f)(numbers, positions, *stacked)
        nbls = vl._lists(model, systems)
        out = torch.func.vmap(model, in_dims=0)(stack(systems), stack(nbls))
        return out - manual

    one_atom = ("other", "periodic_one_atom")
    triclinic = ("other", "periodic_triclinic")
    return {
        "vmap_lattices_one_atom_d3": vmap_lattices,
        "vmap_stacked_lists_d3": vmap_stacked_lists,
        "diamond_eeqbc_sparse": against_ref(
            bind_sparse, ("other", "diamond"), "cn_eeqbc"
        ),
        "diamond_d4_dense": against_ref(
            bind_dense, ("other", "diamond"), "cn_d4"
        ),
        "ammonia_eeqbc_en_dense": against_ref(
            bind_dense, ("x23", "ammonia"), "cn_eeqbc_en"
        ),
        "acetic_gfn2_precomputed": against_ref(
            bind_precomputed, ("x23", "acetic"), "cn_gfn2"
        ),
        "triclinic_one_atom_gfn2_dense": batch_against_ref(
            bind_dense, (triclinic, one_atom), "cn_gfn2"
        ),
        "one_atom_d3_sparse": against_ref(bind_sparse, one_atom, "cn_d3"),
    }


def child(seed: int) -> None:
    t0 = time.perf_counter()
    import test.conftest  # noqa: F401  (seeds, deterministic algorithms)

    import torch

    probes = _probes()
    names = list(probes)
    random.Random(seed).shuffle(names)
    first_name = names[0]
    for call in (1, 2):
        for name in names:
            try:
                dev = probes[name]().detach().double()
                flat = dev.abs().flatten()
                idx = int(flat.argmax())
                out = {
                    "probe": name,
                    "call": call,
                    "first_in_process": call == 1 and name == first_name,
                    "max": float(flat[idx]),
                    "argmax": idx,
                }
                if out["max"] > THRESHOLD:
                    out["dev"] = [float.hex(x) for x in dev.flatten().tolist()]
                    out["dev_repr"] = [repr(x) for x in dev.flatten().tolist()]
            except Exception as e:  # report, never hide
                out = {"probe": name, "call": call, "error": repr(e)}
            print(json.dumps(out), flush=True)
    print(
        json.dumps(
            {
                "meta": True,
                "seed": seed,
                "threads": torch.get_num_threads(),
                "capability": torch.backends.cpu.get_cpu_capability(),
                "seconds": time.perf_counter() - t0,
            }
        ),
        flush=True,
    )


def driver(rounds: int) -> int:
    results = []
    for variant, extra in VARIANTS_ENV.items():
        env = {**os.environ, **extra}
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [os.getcwd(), os.environ.get("PYTHONPATH")])
        )
        for r in range(rounds):
            procs = [
                subprocess.Popen(
                    [sys.executable, __file__, "child", str(r * 4 + k)],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for k in range(4)
            ]
            for k, p in enumerate(procs):
                out, err = p.communicate()
                if p.returncode != 0:
                    print(f"[{variant} r{r} c{k}] exit {p.returncode}:\n{err}")
                for line in out.splitlines():
                    rec = json.loads(line)
                    rec.update(variant=variant, round=r, child=k)
                    results.append(rec)

    print("\n==== summary: max deviation per (variant, probe, call) ====")
    summary: dict[tuple, list[float]] = {}
    for rec in results:
        if "max" in rec:
            key = (rec["variant"], rec["probe"], rec["call"])
            summary.setdefault(key, []).append(rec["max"])
    for key in sorted(summary):
        vals = summary[key]
        over = sum(v > THRESHOLD for v in vals)
        print(
            f"{key[0]:8s} {key[1]:32s} call{key[2]}  "
            f"max={max(vals):.3e}  over={over}/{len(vals)}"
        )

    metas = [rec for rec in results if rec.get("meta")]
    caps = sorted({(m["capability"], m["threads"]) for m in metas})
    print("capability/threads seen:", caps)

    errors = [rec for rec in results if "error" in rec]
    for rec in errors[:20]:
        print("ERROR", rec)

    hits = [rec for rec in results if rec.get("max", 0.0) > THRESHOLD]
    print(f"\n==== {len(hits)} deviations above {THRESHOLD:g} ====")
    for rec in hits:
        print(json.dumps(rec))

    with open("diag_cn_flake.json", "w") as fh:
        json.dump(results, fh)
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        child(int(sys.argv[2]))
    else:
        sys.exit(driver(int(os.environ.get("DIAG_ROUNDS", "15"))))
