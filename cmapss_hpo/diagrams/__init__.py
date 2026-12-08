"""Schematic figures of the report (drawn, not plotted from results).

    python -m cmapss_hpo.diagrams        # writes results/diagrams/ (.png at 300 dpi and .pdf)

  diagram_problem            the task: sensor histories -> a model with tuned hyperparameters -> remaining useful life
  diagram_models             the four pipelines and the hyperparameters that are tuned
  diagram_protocol           the three phases of the protocol and what each of them may read
  diagram_consistency_loss   the degradation-consistency loss of extension E

The schematics read the configuration and the training file only: two of them show sensor windows
of one training engine, and the numbers in the protocol schematic are computed from the
configuration. They never read the test set. Like the data figures they have no title; the
captions are written by cmapss_hpo.report.
"""
from __future__ import annotations

from .. import config
from . import consistency_loss, models, problem, protocol

MODULES = (problem, models, protocol, consistency_loss)
NAMES = tuple(m.NAME for m in MODULES)


def main(argv=None) -> int:
    config.setup_console()
    out = config.RESULTS_DIR / "diagrams"
    problems = sum(m.draw(out) for m in MODULES)
    note = f"; {problems} layout problem(s) are listed above" if problems else ""
    print(f"[diagrams] wrote {out}{note}", flush=True)
    return 0
