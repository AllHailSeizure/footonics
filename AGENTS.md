# AGENTS.md

Repository-wide instructions for agents. Read [CONTRIBUTING.md](CONTRIBUTING.md) before contributing; its review loop is mandatory.

- The project outline is in the wiki. Work from a numbered issue associated with milestone `M#`; issue titles follow `10.2 — Title` for milestone 10, part 2.
- `src/footonics/` is the installed Python package, organized by physical domain. `tests/` contains fast offline tests; `scripts/` contains maintenance and verification utilities. Do not create milestone-numbered packages or top-level milestone folders.
- Keep the first implementation scientifically transparent and validated; profile before introducing a native fast path and retain an independent reference.
- Specify units, boundary conditions, material/source models, convergence tolerances and independent reference values. Never silently relax acceptance gates or claim a physics feature that is unimplemented.
- Prefer a narrow PR per issue. Do not mix changes to top-level Markdown with code/config changes in the same PR (bootstrap excepted). Keep generated arrays and raw data out of Git; report long verification runs on the issue.
- Target `master` and run `python -m pip install -e ".[dev]"`, `python -m pytest`, and `python scripts/repo_hygiene.py`.
- **Comment `@codex review` on every ready PR, fix and test findings, push, comment `@codex review` again, and repeat until the current head has a completed green review with no unresolved findings.** A new commit invalidates the previous review. CI passing is not review approval. Never bypass the gate or merge without maintainer authorization.
