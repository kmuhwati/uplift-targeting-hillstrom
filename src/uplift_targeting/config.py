"""Central configuration: paths, random seed and business assumptions.

Every number that drives a business conclusion lives here so a reviewer can
change one assumption and re-run the whole pipeline.
"""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "hillstrom.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"

SEED = 42

CONTROL = "No E-Mail"
ARMS = ("Mens E-Mail", "Womens E-Mail")
OUTCOMES = ("visit", "conversion", "spend")

# Pre-treatment covariates (all measured before the campaign was sent).
NUMERIC = ["recency", "history", "mens", "womens", "newbie"]
CATEGORICAL = ["zip_code", "channel"]


@dataclass(frozen=True)
class Economics:
    """Unit economics used to turn incremental spend into profit.

    The dataset only records revenue, so margin and contact cost are explicit
    assumptions. The policy section sweeps contact cost to show how sensitive
    the targeting decision is to them.
    """

    gross_margin: float = 0.35          # share of revenue kept after COGS
    cost_per_email: float = 0.15        # send cost + unsubscribe/fatigue cost, USD
    cost_grid: tuple = field(default=(0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60))


ECON = Economics()
