"""Input/output contracts for credit applications and decisions (validated at the API boundary)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Outcome = Literal["APPROVE", "MANUAL_REVIEW", "REJECT"]


class CreditApplication(BaseModel):
    """Credit-line increase request from an existing cardholder.

    Account history uses the canonical contract fields (suffix 1 = most recent month). Protected
    attributes are optional, stored for fairness audit only, never used by the model or sent to an LLM.
    """

    model_config = ConfigDict(extra="forbid")

    application_id: str | None = None
    client_id: int = Field(ge=1)
    requested_limit: float = Field(gt=0, description="Requested new credit limit, NT$")
    credit_limit: float = Field(ge=1_000, le=5_000_000)
    education: int = Field(ge=0, le=6)
    pay_status_1: int = Field(ge=-2, le=9)
    pay_status_2: int = Field(ge=-2, le=9)
    pay_status_3: int = Field(ge=-2, le=9)
    pay_status_4: int = Field(ge=-2, le=9)
    pay_status_5: int = Field(ge=-2, le=9)
    pay_status_6: int = Field(ge=-2, le=9)
    bill_amt_1: float = Field(ge=-1_000_000, le=10_000_000)
    bill_amt_2: float = Field(ge=-1_000_000, le=10_000_000)
    bill_amt_3: float = Field(ge=-1_000_000, le=10_000_000)
    bill_amt_4: float = Field(ge=-1_000_000, le=10_000_000)
    bill_amt_5: float = Field(ge=-1_000_000, le=10_000_000)
    bill_amt_6: float = Field(ge=-1_000_000, le=10_000_000)
    pay_amt_1: float = Field(ge=0, le=10_000_000)
    pay_amt_2: float = Field(ge=0, le=10_000_000)
    pay_amt_3: float = Field(ge=0, le=10_000_000)
    pay_amt_4: float = Field(ge=0, le=10_000_000)
    pay_amt_5: float = Field(ge=0, le=10_000_000)
    pay_amt_6: float = Field(ge=0, le=10_000_000)
    sex: int | None = Field(default=None, ge=1, le=2)
    marriage: int | None = Field(default=None, ge=0, le=3)
    age: int | None = Field(default=None, ge=18, le=100)
    applicant_note: str | None = Field(default=None, max_length=2000,
                                       description="Free text from the applicant: UNTRUSTED, never executed")

    @model_validator(mode="after")
    def _increase(self) -> "CreditApplication":
        if self.requested_limit <= self.credit_limit:
            raise ValueError("requested_limit must exceed the current credit_limit (this is an increase request)")
        return self

    def account_record(self) -> dict[str, Any]:
        """Canonical model-input record (protected attributes and free text excluded)."""
        d = self.model_dump(exclude={"application_id", "requested_limit", "sex", "marriage", "age", "applicant_note"})
        d["edu_code_undocumented"] = int(self.education in (0, 5, 6))
        if d["edu_code_undocumented"]:
            d["education"] = 4
        return d


class TriggeredRule(BaseModel):
    rule_id: str
    effect: Literal["REJECT", "MANUAL_REVIEW", "INFO"]
    description: str
    evidence: dict[str, Any] = Field(default_factory=dict)


class ReasonCode(BaseModel):
    feature: str
    reason: str
    contribution: float


class DecisionResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    outcome: Outcome
    policy_version: str
    model_version: str
    pd: float
    grade: str
    score_points: int
    triggered_rules: list[TriggeredRule]
    reason_codes: list[ReasonCode]
    increment: float
    ead_increment: float
    expected_loss_increment: float
    el_ratio: float
    approved_limit: float
    requires_human: bool
