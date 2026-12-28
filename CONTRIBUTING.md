# Contributing to WellResponse

## Reporting a problem

Search the [issue tracker](https://github.com/LukasMosser/wellresponse/issues) for the same symptom. If you can reproduce it on another case, add your evidence to that thread. For a new issue, choose a form.

| Form | What makes it actionable |
|---|---|
| [Bug](https://github.com/LukasMosser/wellresponse/issues/new?template=01-bug.yml) | A minimal failing command or Python call, versions and observed output |
| [Numerical discrepancy](https://github.com/LukasMosser/wellresponse/issues/new?template=02-numerics.yml) | A synthetic pressure and rate history, reference, tolerance, settings and first significant difference |
| [Feature](https://github.com/LukasMosser/wellresponse/issues/new?template=03-feature.yml) | A concrete well-test interpretation question and a success criterion |
| [Task](https://github.com/LukasMosser/wellresponse/issues/new?template=04-task.yml) | One scoped change, constraints and verification commands |

Keep issues public-safe. Use synthetic examples, omit client data and remove credentials and local paths. Report vulnerabilities [privately](SECURITY.md).

## Testing a change

Start a branch from current `main`. From the repository root, run the checks below using Python 3.12 and uv.

~~~sh
uv sync --locked --all-extras
uv run --locked ruff check src tests examples .github/scripts
uv run --locked ruff format --check src tests examples .github/scripts
uv run --locked --all-extras python -m pytest -q
uv run --locked python -m unittest discover -s .github/scripts -p 'test_*.py'
uv run --locked python .github/scripts/check_docs.py
~~~

Include a regression test for a bug. For a numerical change, give units, sign conventions, lag grid, pressure and rate weights, smoothing and a reference independent of the code under test. Keep the validation history separate from parameter selection. Show the effect on recovered responses as well as pressure error. For interference, check an isolated pair whenever possible.

Open a pull request with a short explanation, the relevant issue and your test results. Include the reproduction command and explain the scientific reason for any changed benchmark values. The [automation guide](docs/automation.md) describes triage, required checks and releases.
