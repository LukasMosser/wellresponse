# WellResponse on GitHub

## Issues and reviews

[Open a report](https://github.com/LukasMosser/wellresponse/issues/new/choose) with a synthetic example. Intake applies an area label from the form. Maintainers move issues from `triage` to `needs info` or `ready`. Assignment moves a report to `in progress`. Removing the last assignee returns an in-progress report to `ready`. Closing removes the workflow stage. Reports do not start paid agent jobs.

The pull request labeler reads filenames from GitHub without checking out the proposed code. Review the labels before merging. Release notes group changes by these labels. Mark incompatible changes `breaking change`. Weekly grouped Dependabot updates cover uv and GitHub Actions.

## CI

[CI](https://github.com/LukasMosser/wellresponse/actions/workflows/ci.yml) runs on pull requests, merges to `main`, merge groups and manual requests. It checks formatting, lint, local guide links, notebook syntax, automation and archived benchmark results. The matrix runs pytest and a CLI replay on Python 3.10, 3.12 and 3.14 on Linux and Python 3.12 on macOS and Windows. A separate job installs both distribution formats in temporary environments outside the checkout and checks the two Imperial fits.

Pull requests must be up to date, resolve review threads and pass `CI gate` before squash merge. No second maintainer is required. The main branch disallows deletion and force pushes. Version tags matching `v*` cannot be updated or deleted.

## Release checklist

1. Merge a pull request updating the stable `X.Y.Z` version in `pyproject.toml`, `uv.lock` and any version-specific documentation. Wait for the push CI on that exact `main` commit.
2. As repository owner, run [Release](https://github.com/LukasMosser/wellresponse/actions/workflows/release.yml) from `main`. Enter the matching `vX.Y.Z` tag and leave publishing off. This rehearsal tests the same wheel and source distribution on all three operating systems. The run stores them with `SHA256SUMS` for 14 days.
3. Review the results and the changes since the previous release. Recheck the main commit. To publish, start a fresh run for that version with publishing enabled. A full rerun is needed after a failed job because artifacts are scoped to the run attempt.
4. The publishing path attests the packages, verifies hashes and checks that `main` still points to the tested commit. It creates the tag or verifies an existing one points to the same revision. The final job creates a [GitHub Release](https://github.com/LukasMosser/wellresponse/releases) with generated notes. Only that job receives repository contents write permission. There is no automatic PyPI upload.

To rehearse from the CLI, substitute the current version.

~~~sh
gh workflow run release.yml --ref main -f tag=v0.9.0 -F publish=false
~~~

After publication, download both distributions and the checksum file into a fresh directory. On Linux, verify them with `sha256sum --check SHA256SUMS`. Check provenance with `gh attestation verify FILE --repo LukasMosser/wellresponse` for each distribution.

## Repository configuration

In a trusted checkout with administrative GitHub CLI access, run `python .github/scripts/configure.py --rules` to preview label and ruleset changes. To apply them add `--apply`. The configuration script targets only the public upstream repository. Apply the rules after the initial CI gate has run. Keep private vulnerability reporting enabled and use squash merging with automatic cleanup of merged branches.
