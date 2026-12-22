# Numerical research by thesis question

Each `RQ-X.py` owns its `RQ-X/` result directory next to the script. The
directory is resolved from the script path, independently of the working
directory. The shared `_runner.py` passes that path to the script's `run()`.

| Entry point | Research question | Results |
|---|---|---|
| `RQ-1.py` | Hand reconstruction accuracy | `RQ-1/` |
| `RQ-2.py` | Object tracking accuracy | `RQ-2/` |
| `RQ-3.py` | Cross-embodiment retargeting feasibility | `RQ-3/` |
| `RQ-4.py` | Gripper state transfer | `RQ-4/` |
| `RQ-5.py` | Object-aware retargeting | `RQ-5/` |
| `RQ-6.py` | 3DGS reconstruction and novel-view fidelity | `RQ-6/` |
| `RQ-7.py` | Robot compositing consistency | `RQ-7/` |
| `RQ-8.py` | Coverage and yield of dataset expansion | `RQ-8/` |

The questions follow `paper/thesis/chapters/chapter1.tex`, section `sec:rq`.
The evaluation methodology is in `paper/thesis/chapters/chapter3.tex`, section
`sec:hocap-method`. Each entry point is currently an explicit scaffold:
`--help` succeeds without creating artifacts; a normal invocation exits with
code 2 until its numerical protocol is implemented. No measurements have been
run or imported into these directories.

Run through the existing Docker Compose configuration, for example:

```bash
docker compose run --rm terminal python3 experiments/numerical-research/RQ-1.py --help
```

Implement each protocol in its own `run(results_dir)` and write its reports,
tables, figures and other generated artifacts under that supplied directory.
Reuse the public `viki` APIs for pipeline stages. The local `.gitignore` keeps
generated results out of Git; `.gitkeep` preserves the eight directory paths.
