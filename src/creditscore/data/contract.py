"""Data contract for the account-behaviour feed (canonical schema).

Month index convention: suffix 1 = most recent statement (Sep 2005), 6 = oldest (Apr 2005).
Source documentation: UCI dataset #350 (Yeh & Lien, 2009). Codes not documented by the source
are listed explicitly as ``undocumented`` so that validation reports them instead of failing hard.
"""
from __future__ import annotations

from dataclasses import dataclass, field

MONTHS = range(1, 7)

# Raw source column -> canonical column
SOURCE_RENAME: dict[str, str] = {
    "ID": "client_id",
    "LIMIT_BAL": "credit_limit",
    "SEX": "sex",
    "EDUCATION": "education",
    "MARRIAGE": "marriage",
    "AGE": "age",
    "PAY_0": "pay_status_1",
    **{f"PAY_{m}": f"pay_status_{m}" for m in range(2, 7)},
    **{f"BILL_AMT{m}": f"bill_amt_{m}" for m in MONTHS},
    **{f"PAY_AMT{m}": f"pay_amt_{m}" for m in MONTHS},
    "default payment next month": "default_next_month",
}


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    dtype: str                      # "int" | "float"
    nullable: bool = False
    min: float | None = None
    max: float | None = None
    allowed: tuple[int, ...] | None = None          # documented codes
    undocumented: tuple[int, ...] = ()               # observed in source, not documented
    monetary: bool = False
    protected: bool = False
    description: str = ""


@dataclass(frozen=True)
class DataContract:
    name: str
    version: str
    columns: tuple[ColumnSpec, ...]
    primary_key: str = "client_id"
    target: str | None = "default_next_month"
    extra: dict = field(default_factory=dict)

    def column(self, name: str) -> ColumnSpec:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(name)

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.columns]

    def feature_columns(self) -> list[str]:
        return [c.name for c in self.columns if c.name not in (self.primary_key, self.target)]


def _columns() -> tuple[ColumnSpec, ...]:
    cols: list[ColumnSpec] = [
        ColumnSpec("client_id", "int", min=1, description="Account identifier (not a feature)"),
        ColumnSpec("credit_limit", "float", min=1_000, max=5_000_000, monetary=True,
                   description="Current credit limit, NT$ (individual + supplementary)"),
        ColumnSpec("sex", "int", allowed=(1, 2), protected=True, description="1=male, 2=female"),
        ColumnSpec("education", "int", allowed=(1, 2, 3, 4), undocumented=(0, 5, 6),
                   description="1=graduate school, 2=university, 3=high school, 4=others"),
        ColumnSpec("marriage", "int", allowed=(1, 2, 3), undocumented=(0,), protected=True,
                   description="1=married, 2=single, 3=others"),
        ColumnSpec("age", "int", min=18, max=100, protected=True, description="Age in years"),
    ]
    for m in MONTHS:
        cols.append(ColumnSpec(
            f"pay_status_{m}", "int", allowed=tuple(range(-1, 10)), undocumented=(-2, 0),
            description=f"Repayment status, month t-{m - 1}: -1=paid duly, k=k months delay "
                        "(-2/0 undocumented; commonly read as no consumption / revolving)"))
    for m in MONTHS:
        cols.append(ColumnSpec(f"bill_amt_{m}", "float", min=-1_000_000, max=10_000_000, monetary=True,
                               description=f"Bill statement amount, month t-{m - 1}, NT$ (negative = credit balance)"))
    for m in MONTHS:
        cols.append(ColumnSpec(f"pay_amt_{m}", "float", min=0, max=10_000_000, monetary=True,
                               description=f"Amount paid during month t-{m - 1}, NT$"))
    cols.append(ColumnSpec("default_next_month", "int", allowed=(0, 1),
                           description="Target: default payment in the following month"))
    return tuple(cols)


ACCOUNT_CONTRACT = DataContract(name="account_behaviour_feed", version="1.0", columns=_columns())
