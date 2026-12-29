# Contributing to Footonics

## Plan before implementation

- The wiki holds the project outline and agreed physical/numerical scope.
- Milestones are named exactly `M1`, `M2`, … `M10`.
- Issues use `1.1 — Descriptive title`, `1.2 — Descriptive title`, etc.; `10.2` means milestone 10, part 2. Associate the issue with its corresponding milestone. GitHub's own issue number is separate.
- Each implementation issue states the goal, dependencies, scope, validation criteria and exclusions. Do not silently expand scope or change a scientific acceptance threshold.
- Organize the source by physical domain under `src/footonics/`, not by milestone number.

## Required PR review loop

All changes after the initial bootstrap go through a pull request targeting `master`. Small, independently reviewable changes are preferred.

**Review scope.** The full current-head Codex review loop applies to all
substantive changes, including code, physics, numerical methods, data,
tests, CI, dependencies, security, governance, and releases. A narrow
documentation exception is available only for a complete same-repository
textual diff modifying existing regular non-executable README.md or
Markdown below docs/ (at most ten files and 200 changed lines, with no
additions/deletions/renames of files or mode changes). Governance, security,
license, release, benchmark, test, verification, research and report paths
are excluded. Explicit review requests and unresolved findings still require
review. If eligibility is unclear or the gate cannot verify the diff, use
full review. Wait for the required Codex check's explicit documentation
exemption, all required CI, and maintainer merge authorization before merging
an exempt PR. This is not a review approval or a bypass.


1. Branch from current `master`, implement the issue, and run the relevant fast offline tests and hygiene checks. Open a PR with `Closes #<issue-number>` when appropriate. Report the validation actually run and any limitations.
2. **For non-exempt PRs, as soon as the PR is ready, the contributing agent must comment exactly `@codex review` on the PR.** Wait for Codex's review; CI alone is not approval.
3. Address every actionable finding with a fix and regression test where appropriate. Reply to review threads with what changed, or explain with evidence if a finding does not apply. Push the fixes.
4. **Comment `@codex review` again after the push.** Repeat review → fix → test → push → review until Codex explicitly reports a green light on the *current head commit* (completed code review and no unresolved findings). A previous review is stale after any new commit or base-branch update. Never treat a missing response, a request acknowledgement, or green CI as a green light.
5. For a non-exempt PR, merge only when required CI is green, Codex has cleared the current head, and the maintainer's merge authorization is present. Do not add `automerge` before those conditions are met; agents must not bypass protection. The shared automerge workflow is an opt-in, not permission to self-approve.

For non-exempt PRs, the `Codex review gate` check reconciles the Codex connector's current-head review summary. If the bot does not respond or the check cannot see a matching completed summary, keep the PR open. The repository owner may need to enable Codex review for the repository in Codex settings. The optional `review` label shortcut requires a separately configured `CODEX_REVIEW_TOKEN`; the direct comment works independently when the app is enabled.

## Verification and releases

Use analytic limits and independent published/reference results. Keep measurement units, configurations, tolerances and data provenance explicit. Test convergence and distinguish numerical verification from observational validation. Do not lower a gate to make a run pass. Keep expensive production runs and raw scientific arrays out of PR CI and Git history; record metrics and reproducible configuration on the issue.

Use `python -m pip install -e ".[dev]"`, then `python -m pytest` and `python scripts/repo_hygiene.py`. Test the built wheel and source distribution outside the checkout. The manual publish workflow requires the selected version to match `pyproject.toml`, a matching package version, and successful CI for the selected default-branch commit. Configure PyPI Trusted Publishing before the first release. Never dispatch publication without maintainer authorization.
