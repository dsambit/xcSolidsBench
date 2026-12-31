# xcSolidsBench

Tests of exchange-correlation functionals in solids. Our own plane-wave solver nonlocalXCPW is the primary and default code for every plane-wave
calculation (user 2026-12-27); the interface to Quantum ESPRESSO was removed. Design: DESIGN.md (authoritative; update it with every design change).

## Binding rules
- The solver is the package `nonlocalxcpw` (repository nonlocalXCPW, with its own rules in CLAUDE.md there); it knows nothing of systems, cases or records, which are in `bench`.
- Point functionals run with the full H in double precision. No tolerance is loosened for speed.
- CLEAN ROOM (user 2026-11-10): written from the physics and from public sources and documentation. Never open, read, copy or adapt code from a collaborator's
  fork of the model repository or from any "scanfam" repository.
- `xchole` (xcHoleModelMeta, branch main) is used read-only through its public functions; the rules in its `doctrines/` apply here where they fit.
- One clear design, not a menu; no branching, fallbacks or clips in the numerics; failures raise. Superseded code is deleted; the git history keeps it.
- Moments, gaps and lattice constants are validation data: never in an objective, never used to choose a parameter.
- No SCAN in runs or tables. Never cite a paper that has not been read.
- Finished notes go to `reports/`, each in its own folder with data and `make.py`; explorations go to `explore/` and import the package read-only.

## Laptop and Perlmutter
- Laptop: light work only (`source ../env.sh`, then with `PYTHONPATH=src:../xcHoleModelMeta/src`: `uv run --no-sync --project .. python -m pytest`); no grid data, only JSON, CSV and tables come back.
- Perlmutter: write only inside $W=/pscratch/sd/d/dsambit/xc_functional_dev; code reaches it only via git (bare remote `perlmutter` = $W/xcSolidsBench.git); runs through
  `scripts/perlmutter/launch_planewave.sh`; one interactive GPU allocation of ours at a time; every launch is logged in xcHoleModelMeta's ROSTER.md.

## Git
- Branch main only; no new branches without the user's permission. Commit by pathspec: `git commit -m "..." -- <paths>`.
- Remotes: `origin` (private GitHub) and `perlmutter`; push main to both.
