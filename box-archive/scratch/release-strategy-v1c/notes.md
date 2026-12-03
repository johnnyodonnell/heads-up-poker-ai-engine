Trained strategy **v1c** (card abstraction **a10k**), built from commit 01ed9eff67cb2d79bea601e5e42beb7721e4136c.

Restore it on the box (or any machine with `gh`, `zstd` and this repo):

    cfr/release_restore.sh strategy-v1c                 # abstraction + strategy (what serving needs)
    cfr/release_restore.sh strategy-v1c --checkpoints   # also the solver checkpoints, to keep training

then serve it: `echo v1c > $HU_HOME/current_run && pm2 restart hu-engine`.

| Asset | Restores to |
|---|---|
| abstraction-a10k.tar.zst | `data/a10k/` |
| strategy-v1c.tar.zst | `strategies/v1c/` |
| checkpoint-v1c-sN.zst.partNN | `runs/v1c/sN/solver.ckpt` (concatenate the parts, then zstd -d) |
| SHA256SUMS | checksums of the original files |
