"""Why the SCF of a slab is slow with a VV10-type term: python variants.py meta|std|masked CASE_LIST OUT [gpu].
    meta     metaVV10 as installed
    std      standard VV10 for a closed shell: no gradient factor in the local term (LAMBDA = 0)
    masked   metaVV10 with the potential of the nonlocal part multiplied by n^2/(n^2 + N1^2). A diagnostic, not a model: the potential is then not the
             derivative of the energy, so its converged energy is not to be used; it tells whether the spike in the vacuum slows the SCF."""
import sys

from xchole.metavv10 import local

KIND, N1 = sys.argv[1], 1e-5
assert KIND in ("meta", "std", "masked"), KIND
if KIND == "std":
    local.LAMBDA = 0.0                     # before the first trace
from xcsb.__main__ import main                                                                    # noqa: E402
from xcsb.planewave import metavv10 as M                                                          # noqa: E402

if KIND == "masked":
    full = M.WithMetaVV10.nonlocal_part

    def masked(self, spins):
        n2 = (spins[0]["rho"] + spins[-1]["rho"]) ** 2
        f = n2 / (n2 + N1 * N1)
        e, vs = full(self, spins)
        return e, [tuple(f * x for x in v) for v in vs]
    M.WithMetaVV10.nonlocal_part = masked
sys.argv = [sys.argv[0], "run", "--list", sys.argv[2], "--out", sys.argv[3]] + ["--gpu"] * (sys.argv[4:] == ["gpu"])
sys.exit(main())
