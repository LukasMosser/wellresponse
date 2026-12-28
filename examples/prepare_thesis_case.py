"""Make a local replayable CLI case from Fig. 3.32 and buildup time templates.

No plotted model or deconvolved response enters this file. Leave the
digitized readings out of release bundles. See docs/cumming.md.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pdfplumber

if __package__:
    from .thesis_pressure import ROOT, SHA256
    from .thesis_refit import observations
else:
    from thesis_pressure import ROOT, SHA256
    from thesis_refit import observations


def prepare(pdf, out, papers=False):
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != SHA256:
        raise ValueError("expected the Imperial PDF identified in docs/thesis-pressure.md")
    with pdfplumber.open(pdf, pages=[64, 70, 71]) as doc:
        t, p, s, q = observations({page.page_number: page for page in doc.pages})

    cases = ROOT / "examples" / "cases"
    template = "cumming-papers.json" if papers else "cumming.json"
    case = json.loads((cases / template).read_text())
    case.update(pressure="pressure.csv", rates="rates.csv")
    # The source arrays already contain only the selected buildups. Keep the
    # switch samples assigned by the figure reconstruction, without remasking.
    case["runs"] = [{"name": "digitized", "method": "constrained"}]
    for grid in (case["defaults"]["grid"], case["defaults"]["constraints"]["interference_grid"]):
        grid["tail"][-1] = 100 * (t.max() - s[0])

    out.mkdir(parents=True)
    np.savetxt(
        out / "pressure.csv",
        np.column_stack([t, p]),
        delimiter=",",
        comments="",
        header="hour,p1_psia,p2_psia,p3_psia",
        fmt="%.17g",
    )
    np.savetxt(
        out / "rates.csv",
        np.column_stack([s, q]),
        delimiter=",",
        comments="",
        header="hour,q1_stbd,q2_stbd,q3_stbd",
        fmt="%.17g",
    )
    for name in ("isolated_times.csv", "isolated_rates.csv"):
        shutil.copyfile(cases / name, out / name)
    (out / "case.json").write_text(json.dumps(case, indent=2) + "\n")
    print(f"Saved {np.isfinite(p).sum()} digitized readings and {len(s)} rate periods in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--papers", action="store_true", help="use the 2014 and 2019 equations")
    args = parser.parse_args()
    prepare(args.pdf, args.out, args.papers)
