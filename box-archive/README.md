# Box archive

What was kept from the training box (`asus-nvidia`, `~/Workspace/heads-up-poker-ai-engine/`)
when it was cleaned up on 2026-12-03. The box no longer holds anything for this project.

| Folder | What it is |
|---|---|
| `logs/` | Training logs (v1a–v1d), abstraction builds, LBR, panel, Slumbot and scoring runs; `hands.jsonl` / `decisions.jsonl` / `engine.log` from the served engine (Slumbot session tokens redacted) |
| `evals/` | Eval match summaries by investigation. The raw per-hand dumps (`*.adv`, `*.advfull`, `*.plays`, ~140 MB) from `scoreplays/` and `scorevalid/` were not kept |
| `scratch/` | One-off scripts and their outputs (grids, turn/river checks, LBR comparisons, GPU bandwidth test), release notes, and the last `current_run` (v1d) / `live_mode` (turn) |

The `audit` tool that lived only on the box is now `cfr/tools/audit/`.

## Not kept

- **Strategies and abstractions.** v1c and v1d are in the GitHub releases `strategy-v1c` and
  `strategy-v1d`; restore with `cfr/release_restore.sh strategy-v1d`. v1a and v1b
  (and their a200 / a2k abstractions) were never released and are gone.
- **Training checkpoints** (`runs/`, 78 GB). v1c's checkpoints are in its release; v1d's are not.
- Build output, cargo cache, test binaries, and the deployed web build (rebuild with `cfr/deploy_web.sh`).
