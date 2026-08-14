"""DRDO V&V rigor checklists.

Implements Table 5 and the tailoring activities in Tables 7-9 of the
Revised DRDO V&V Guidelines for AI Software.  The guideline defines only
AIVV_N (Normal), AIVV_E (Extensive), and AIVV_C (Complete); it does not define
R1-R5, numerical completion scores, or automatic approval.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

__all__ = ["RigorLevel", "ChecklistStatus", "ChecklistItem", "Checklist", "RigorChecklistGenerator"]


class RigorLevel(Enum):
    AIVV_N = "AIVV_N (Normal)"
    AIVV_E = "AIVV_E (Extensive)"
    AIVV_C = "AIVV_C (Complete)"

    @classmethod
    def from_value(cls, value: Any) -> "RigorLevel":
        if isinstance(value, cls):
            return value
        text = str(getattr(value, "value", value)).upper()
        if "AIVV_N" in text or text == "NORMAL": return cls.AIVV_N
        if "AIVV_E" in text or text == "EXTENSIVE": return cls.AIVV_E
        if "AIVV_C" in text or text == "COMPLETE": return cls.AIVV_C
        raise ValueError("rigor_level must be AIVV_N, AIVV_E, or AIVV_C")


class ChecklistStatus(Enum):
    PENDING = "PENDING"
    EVIDENCE_PROVIDED = "EVIDENCE_PROVIDED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    GAP = "GAP"


@dataclass
class ChecklistItem:
    item_id: str
    category: str
    activity: str
    requirement: str
    source: str
    status: ChecklistStatus = ChecklistStatus.PENDING
    evidence: Any = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self); data["status"] = self.status.value; return data


@dataclass
class Checklist:
    category: str
    rigor_level: RigorLevel
    items: List[ChecklistItem]
    generated_date: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {"category": self.category, "rigor_level": self.rigor_level.value,
                "items": [item.to_dict() for item in self.items], "generated_date": self.generated_date}


# Table 5 requirements.  Normal is the base; Extensive and Complete add work.
TABLE_5 = {
    "Test Data": {
        "AIVV_N": ["Use relevant data; real data is desirable and synthetic data is used only where real data is unavailable."],
        "AIVV_E": ["Use relevant and synthetic data only when sufficient real data is unavailable; real data is preferable for training and testing."],
        "AIVV_C": ["Test with real data samples covering all possible scenarios; use synthetic data sparingly as augmentation."],
    },
    "Requirements Verification": {
        "AIVV_N": ["Verify functional, non-functional, data, accuracy, consistency, and system-integration requirements."],
        "AIVV_E": ["Also verify target environment, platform, usage, hardware/resource configuration, and system integration requirements."],
        "AIVV_C": ["Also verify SRS performance criteria, constraints, and limitations align with high-level user requirements."],
    },
    "Requirements Validation": {
        "AIVV_N": ["Conduct unit, integration, and interface testing; verify functionality against requirements."],
        "AIVV_E": ["Also conduct formal code review, exploratory testing, and verify software/dataset/model configuration baselines across the lifecycle."],
        "AIVV_C": ["Also use simulation, runtime monitoring, anomaly detection, metamorphic testing, and red teaming; verify drift, bias, security, safety, failover, logging, and reproducibility controls."],
    },
    "Data Validation": {
        "AIVV_N": ["Check data processing/output accuracy, discrepancies, operational relevance, basic source validation, and OOD data verification."],
        "AIVV_E": ["Also perform data quality metrics, standard quality checks, and preprocessing verification."],
        "AIVV_C": ["Also perform rigorous quality, bias/fairness, profiling, and diversity checks."],
    },
    "Model V&V": {
        "AIVV_N": ["Validate model performance, basic model behavior, and user acceptance against requirements."],
        "AIVV_E": ["Also validate controlled-environment behavior, robustness, fairness/bias, adversarial resistance, and monitoring/logging."],
        "AIVV_C": ["Also validate explainability, security, reliability, regulatory compliance, and fail-safe mechanisms with real scenario coverage."],
    },
}


class RigorChecklistGenerator:
    """Create evidence checklists without inventing results or thresholds."""

    def __init__(self, rigor_level: Any = None, evidence: Optional[Dict[str, Any]] = None,
                 system_cl: Optional[Any] = None, ai_module_cl: Optional[Any] = None) -> None:
        if rigor_level is None:
            if system_cl is None or ai_module_cl is None:
                raise ValueError("Provide rigor_level or both system_cl and ai_module_cl for Table 3 mapping.")
            from criticality_level_assessment_module import get_vv_rigor_from_table3, CriticalityLevel, AIModuleCriticalityType
            rigor_level = get_vv_rigor_from_table3(CriticalityLevel.from_enum(system_cl), AIModuleCriticalityType.from_enum(ai_module_cl))
        self.rigor_level = RigorLevel.from_value(rigor_level)
        self.evidence = evidence or {}
        self.checklists: Dict[str, Checklist] = {}

    def _levels_to_include(self) -> List[str]:
        return {RigorLevel.AIVV_N: ["AIVV_N"], RigorLevel.AIVV_E: ["AIVV_N", "AIVV_E"], RigorLevel.AIVV_C: ["AIVV_N", "AIVV_E", "AIVV_C"]}[self.rigor_level]

    def generate_checklist(self, category: str) -> Checklist:
        if category not in TABLE_5:
            raise ValueError("Unknown Table 5 category: " + category)
        items = []
        index = 1
        for level in self._levels_to_include():
            for activity in TABLE_5[category][level]:
                item_id = f"{category[:3].upper()}-{index:03d}"
                evidence = self.evidence.get(item_id)
                status = ChecklistStatus.EVIDENCE_PROVIDED if evidence is not None else ChecklistStatus.PENDING
                items.append(ChecklistItem(item_id, category, activity, level, "DRDO Table 5", status, evidence)); index += 1
        checklist = Checklist(category, self.rigor_level, items)
        self.checklists[category] = checklist
        return checklist

    def generate_all_checklists(self) -> Dict[str, Checklist]:
        return {category: self.generate_checklist(category) for category in TABLE_5}

    def generate_executive_summary(self) -> Dict[str, Any]:
        if not self.checklists: self.generate_all_checklists()
        items = [item for checklist in self.checklists.values() for item in checklist.items]
        return {"rigor_level": self.rigor_level.value, "total_items": len(items),
                "evidence_provided": sum(item.status == ChecklistStatus.EVIDENCE_PROVIDED for item in items),
                "evidence_pending": sum(item.status == ChecklistStatus.PENDING for item in items),
                "approval_status": "EVIDENCE_REVIEW_REQUIRED",
                "note": "DRDO does not define a checklist completion score or automatic approval."}

    def generate_report(self) -> Dict[str, Any]:
        self.generate_all_checklists()
        return {"checklists": {key: value.to_dict() for key, value in self.checklists.items()},
                "summary": self.generate_executive_summary()}

    def run_generation(self):
        report = self.generate_report()
        return self.checklists, report["summary"]
