Trained strategy **v1d** (card abstraction **a10k**), built from commit 7737363f9e7987199c056f8e038e3c843b72a3e2.

Restore it on the box (or any machine with `gh`, `zstd` and this repo):

    cfr/release_restore.sh strategy-v1d                 # abstraction + strategy (what serving needs)

then serve it: `echo v1d > $HU_HOME/current_run && pm2 restart hu-engine`.

| Asset | Restores to |
|---|---|
| abstraction-a10k.tar.zst | `data/a10k/` |
| strategy-v1d.tar.zst | `strategies/v1d/` |
| SHA256SUMS | checksums of the original files |

An archive over GitHub's 2 GiB asset limit is split into `.partNN` pieces:
concatenate them in order, then zstd -d.
