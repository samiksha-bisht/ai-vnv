"""DRDO risk-assessment evidence register.

The DRDO guideline requires the D&D team to identify risks for each task,
assess likelihood and impact against mission objectives, and define mitigation.
It does not prescribe numeric likelihood/impact values, a risk-score formula,
default risks, default mitigations, or an automatic acceptance decision.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["RiskLevel", "Likelihood", "Impact", "Risk", "MissionObjective", "RiskAssessor"]


class RiskLevel(Enum):
    UNASSESSED = "UNASSESSED"
    ACCEPTED = "ACCEPTED_BY_PROJECT"
    MITIGATION_REQUIRED = "MITIGATION_REQUIRED"
    RESIDUAL_RISK_REVIEW = "RESIDUAL_RISK_REVIEW"


class Likelihood(Enum):
    UNASSESSED = "UNASSESSED"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class Impact(Enum):
    UNASSESSED = "UNASSESSED"
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    SEVERE = "SEVERE"


@dataclass
class Risk:
    id: str
    task_id: str
    description: str
    mission_objective_ids: List[str]
    likelihood: Likelihood = Likelihood.UNASSESSED
    impact: Impact = Impact.UNASSESSED
    mitigation: str = ""
    owner: str = ""
    residual_risk: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)
    risk_level: RiskLevel = RiskLevel.UNASSESSED
    created_date: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data.update({"likelihood": self.likelihood.value, "impact": self.impact.value, "risk_level": self.risk_level.value})
        return data


@dataclass
class MissionObjective:
    id: str
    name: str
    description: str
    stakeholder_impact: str = ""
    risks: List[Risk] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self); data["risks"] = [risk.to_dict() for risk in self.risks]; return data


class RiskAssessor:
    """Record the project/D&D risk matrix; never invent a risk result."""

    SOURCE = "DRDO AI V&V Guidelines: section 3.1 and Appendix B Risk Management"

    def __init__(self, mission_objectives: Optional[List[Dict[str, Any]]] = None,
                 risks: Optional[List[Dict[str, Any]]] = None,
                 application_domain: str = "general") -> None:
        self.application_domain = application_domain
        self.mission_objectives = [self._objective(value, index) for index, value in enumerate(mission_objectives or [])]
        self.risks = [self._risk(value, index) for index, value in enumerate(risks or [])]
        self._link_risks()

    @staticmethod
    def _enum(enum_cls, value: Any):
        if isinstance(value, enum_cls): return value
        text = str(getattr(value, "value", value)).upper().replace(" ", "_")
        return enum_cls[text] if text in enum_cls.__members__ else enum_cls.UNASSESSED

    def _objective(self, value: Dict[str, Any], index: int) -> MissionObjective:
        return MissionObjective(str(value.get("id", f"OBJ-{index + 1:03d}")), str(value.get("name", "Unnamed objective")),
                                str(value.get("description", "")), str(value.get("stakeholder_impact", "")))

    def _risk(self, value: Dict[str, Any], index: int) -> Risk:
        likelihood = self._enum(Likelihood, value.get("likelihood"))
        impact = self._enum(Impact, value.get("impact"))
        mitigation = str(value.get("mitigation", "")).strip()
        level = RiskLevel.MITIGATION_REQUIRED if likelihood != Likelihood.UNASSESSED and impact != Impact.UNASSESSED and not mitigation else RiskLevel.UNASSESSED
        if value.get("residual_risk"):
            level = RiskLevel.RESIDUAL_RISK_REVIEW
        if value.get("accepted_by"):
            level = RiskLevel.ACCEPTED
        return Risk(str(value.get("id", f"RISK-{index + 1:03d}")), str(value.get("task_id", "")), str(value.get("description", "")),
                    list(value.get("mission_objective_ids", [])), likelihood, impact, mitigation, str(value.get("owner", "")),
                    str(value.get("residual_risk", "")), dict(value.get("evidence", {})), level)

    def _link_risks(self) -> None:
        by_id = {objective.id: objective for objective in self.mission_objectives}
        for risk in self.risks:
            for objective_id in risk.mission_objective_ids:
                if objective_id in by_id: by_id[objective_id].risks.append(risk)

    def create_risk_matrix(self) -> Dict[str, List[Dict[str, Any]]]:
        matrix: Dict[str, List[Dict[str, Any]]] = {}
        for risk in self.risks:
            key = f"{risk.likelihood.value} x {risk.impact.value}"
            matrix.setdefault(key, []).append(risk.to_dict())
        return matrix

    def assess_mission_objective_risks(self) -> Dict[str, Any]:
        return {objective.id: {"objective": objective.name, "risk_ids": [risk.id for risk in objective.risks],
                               "unassessed": [risk.id for risk in objective.risks if risk.risk_level == RiskLevel.UNASSESSED]}
                for objective in self.mission_objectives}

    def perform_consequence_analysis(self) -> List[Dict[str, Any]]:
        return [{"risk_id": risk.id, "impact": risk.impact.value, "stakeholder_impact": risk.evidence.get("stakeholder_impact"),
                 "consequence_evidence_required": not bool(risk.evidence.get("consequence_analysis"))} for risk in self.risks]

    def create_mitigation_plan(self) -> List[Dict[str, Any]]:
        return [{"risk_id": risk.id, "mitigation": risk.mitigation or "REQUIRED", "owner": risk.owner or "REQUIRED",
                 "residual_risk": risk.residual_risk or "REVIEW_REQUIRED"} for risk in self.risks]

    def generate_risk_report(self) -> Dict[str, Any]:
        gaps = []
        for risk in self.risks:
            if not risk.description: gaps.append(f"{risk.id}: description required")
            if not risk.task_id: gaps.append(f"{risk.id}: task_id required")
            if risk.likelihood == Likelihood.UNASSESSED or risk.impact == Impact.UNASSESSED: gaps.append(f"{risk.id}: D&D likelihood/impact assessment required")
            if not risk.mitigation: gaps.append(f"{risk.id}: mitigation strategy required")
            if not risk.owner: gaps.append(f"{risk.id}: mitigation owner required")
        return {"source": self.SOURCE, "application_domain": self.application_domain,
                "mission_objectives": [objective.to_dict() for objective in self.mission_objectives],
                "risk_matrix": self.create_risk_matrix(), "mitigation_plan": self.create_mitigation_plan(),
                "gaps": gaps, "approval_status": "EVIDENCE_REVIEW_REQUIRED" if gaps else "RESIDUAL_RISK_REVIEW_REQUIRED"}

    def run_risk_assessment(self) -> Tuple[List[Risk], None, str, str, List[Dict[str, Any]]]:
        report = self.generate_risk_report()
        return self.risks, None, report["approval_status"], "Project/D&D approval required; DRDO specifies no risk score.", report["mitigation_plan"]
