"""
================================================================================
V&V RIGOR LEVELS MODULE - PRODUCTION READY
================================================================================
Purpose: Map V&V rigor levels to criticality and assign appropriate V&V levels

Rigor Levels (R1-R5):
- R5 (Maximum Rigor): Formal methods, independent V&V, exhaustive testing
- R4 (High Rigor): Comprehensive testing, third-party review, formal verification
- R3 (Standard Rigor): Standard testing, peer review, automated validation
- R2 (Basic Rigor): Basic testing, documentation review
- R1 (Minimal Rigor): Minimal testing, self-certification

Mapping Factors:
- Criticality Level (CL1-CL5)
- Risk Score (0-100)
- Safety Impact
- Human Oversight Level
- Regulatory Requirements

Usage:
    rigor = VnVRigorAssessor(criticality_level="CL4", risk_score=75)
    level, requirements = rigor.determine_rigor_level()
================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict
import json
import warnings

warnings.filterwarnings('ignore')

__all__ = ['Table3VnVRigorLevel', 'VnVRigorLevel', 'VnVRequirement', 'VnVActivity', 'VnVRigorAssessor']

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# ENUMS AND DATA CLASSES
# ============================================================================

class Table3VnVRigorLevel(Enum):
    """DRDO Table 3 - Suggested V&V levels"""
    AIVV_C = "AIVV_C - Complete V&V (Mandatory for high criticality/impact)"
    AIVV_E = "AIVV_E - Extensive V&V (Substantial testing and verification)"
    AIVV_N = "AIVV_N - Normal V&V (Standard verification activities)"

    @classmethod
    def from_matrix(cls, cl: str, aicl: str = 'AICL_H'):
        cl_norm = str(cl).upper().strip()
        aicl_norm = str(aicl).upper().strip()
        # Table 3 Suggested V&V Levels (DRDO Guidelines)
        if cl_norm == 'CL1':
            return cls.AIVV_C
        elif cl_norm == 'CL2':
            return cls.AIVV_C if aicl_norm == 'AICL_H' else cls.AIVV_E
        elif cl_norm == 'CL3':
            return cls.AIVV_E if aicl_norm in ['AICL_H', 'AICL_M'] else cls.AIVV_N
        elif cl_norm == 'CL4':
            return cls.AIVV_E if aicl_norm == 'AICL_H' else cls.AIVV_N
        elif cl_norm == 'CL5':
            return cls.AIVV_E if aicl_norm == 'AICL_H' else cls.AIVV_N
        return cls.AIVV_E

class VnVRigorLevel(Enum):
    """V&V Rigor levels R1-R5 (Aligned with Table 3 AIVV levels)"""
    R5_MAXIMUM = "R5 - Maximum Rigor (AIVV_C)"
    R4_HIGH = "R4 - High Rigor (AIVV_C/E)"
    R3_STANDARD = "R3 - Standard Rigor (AIVV_E)"
    R2_BASIC = "R2 - Basic Rigor (AIVV_N)"
    R1_MINIMAL = "R1 - Minimal Rigor (AIVV_N)"
    
    def get_color(self):
        """Get color for visualization"""
        colors = {
            "R5 - Maximum Rigor": "#8B0000",  # Dark Red
            "R4 - High Rigor": "#DC143C",     # Crimson
            "R3 - Standard Rigor": "#FFA500", # Orange
            "R2 - Basic Rigor": "#FFD700",    # Gold
            "R1 - Minimal Rigor": "#90EE90"   # Light Green
        }
        return colors.get(self.value, "#808080")
    
    def get_effort(self):
        """Get estimated effort level"""
        efforts = {
            "R5 - Maximum Rigor": "Very High (500-1000+ hours)",
            "R4 - High Rigor": "High (200-500 hours)",
            "R3 - Standard Rigor": "Medium (50-200 hours)",
            "R2 - Basic Rigor": "Low (10-50 hours)",
            "R1 - Minimal Rigor": "Minimal (1-10 hours)"
        }
        return efforts.get(self.value, "Unknown")
    
    def get_independence(self):
        """Get required independence level"""
        independence = {
            "R5 - Maximum Rigor": "Independent Third-Party V&V",
            "R4 - High Rigor": "Independent Team within Organization",
            "R3 - Standard Rigor": "Peer Review within Team",
            "R2 - Basic Rigor": "Developer Self-Check",
            "R1 - Minimal Rigor": "No Independence Required"
        }
        return independence.get(self.value, "Unknown")

@dataclass
class VnVRequirement:
    """V&V requirements for a rigor level"""
    level: VnVRigorLevel
    testing_requirements: List[str]
    documentation_requirements: List[str]
    review_requirements: List[str]
    tools_required: List[str]
    acceptance_criteria: List[str]
    effort_estimate: str
    independence_level: str
    deliverables: List[str]

@dataclass
class VnVActivity:
    """Specific V&V activity"""
    activity_id: str
    name: str
    description: str
    rigor_levels: List[VnVRigorLevel]
    mandatory: bool
    estimated_duration: str
    tools: List[str]
    deliverables: List[str]

# ============================================================================
# V&V RIGOR MATRIX
# ============================================================================

RIGOR_MAPPING_MATRIX = {
    # (criticality_score_range, risk_score_range, safety_level) -> rigor_level
    'R5_MAXIMUM': {
        'criticality_min': 85,
        'risk_min': 80,
        'safety_levels': ['critical'],
        'domains': ['aerospace', 'medical'],
        'oversight_levels': ['Manual Control']
    },
    'R4_HIGH': {
        'criticality_min': 70,
        'risk_min': 60,
        'safety_levels': ['high', 'critical'],
        'domains': ['automotive', 'medical'],
        'oversight_levels': ['Partial Automation', 'Manual Control']
    },
    'R3_STANDARD': {
        'criticality_min': 50,
        'risk_min': 40,
        'safety_levels': ['medium', 'high'],
        'domains': ['financial', 'general'],
        'oversight_levels': ['High Automation', 'Partial Automation']
    },
    'R2_BASIC': {
        'criticality_min': 30,
        'risk_min': 20,
        'safety_levels': ['low', 'medium'],
        'domains': ['general'],
        'oversight_levels': ['Conditional Automation', 'High Automation']
    },
    'R1_MINIMAL': {
        'criticality_min': 0,
        'risk_min': 0,
        'safety_levels': ['none', 'low'],
        'domains': ['general'],
        'oversight_levels': ['Full Automation', 'Conditional Automation']
    }
}

# Domain-specific modifiers
DOMAIN_MODIFIERS = {
    'aerospace': {'rigor_shift': 1, 'min_rigor': VnVRigorLevel.R4_HIGH},
    'medical': {'rigor_shift': 1, 'min_rigor': VnVRigorLevel.R3_STANDARD},
    'automotive': {'rigor_shift': 0, 'min_rigor': VnVRigorLevel.R3_STANDARD},
    'financial': {'rigor_shift': -1, 'min_rigor': VnVRigorLevel.R2_BASIC},
    'general': {'rigor_shift': -2, 'min_rigor': VnVRigorLevel.R1_MINIMAL}
}

# ============================================================================
# V&V ACTIVITIES DATABASE
# ============================================================================

VnV_ACTIVITIES = [
    VnVActivity(
        activity_id="VV-001",
        name="Requirements Verification",
        description="Verify requirements are complete, consistent, and testable",
        rigor_levels=[VnVRigorLevel.R5_MAXIMUM, VnVRigorLevel.R4_HIGH, 
                     VnVRigorLevel.R3_STANDARD, VnVRigorLevel.R2_BASIC],
        mandatory=True,
        estimated_duration="1-4 weeks",
        tools=["Requirements Management Tool", "Traceability Matrix"],
        deliverables=["Verified Requirements Document", "Traceability Report"]
    ),
    VnVActivity(
        activity_id="VV-002",
        name="Unit Testing",
        description="Test individual components and functions",
        rigor_levels=[VnVRigorLevel.R5_MAXIMUM, VnVRigorLevel.R4_HIGH, 
                     VnVRigorLevel.R3_STANDARD, VnVRigorLevel.R2_BASIC],
        mandatory=True,
        estimated_duration="1-3 weeks",
        tools=["Unit Testing Framework", "Code Coverage Tool"],
        deliverables=["Unit Test Suite", "Coverage Report"]
    ),
    VnVActivity(
        activity_id="VV-003",
        name="Integration Testing",
        description="Test interactions between components",
        rigor_levels=[VnVRigorLevel.R5_MAXIMUM, VnVRigorLevel.R4_HIGH, 
                     VnVRigorLevel.R3_STANDARD],
        mandatory=True,
        estimated_duration="1-4 weeks",
        tools=["Integration Test Framework", "API Testing Tool"],
        deliverables=["Integration Test Suite", "Interface Test Report"]
    ),
    VnVActivity(
        activity_id="VV-004",
        name="System Testing",
        description="End-to-end system validation",
        rigor_levels=[VnVRigorLevel.R5_MAXIMUM, VnVRigorLevel.R4_HIGH, 
                     VnVRigorLevel.R3_STANDARD],
        mandatory=True,
        estimated_duration="2-6 weeks",
        tools=["System Test Framework", "Performance Testing Tool"],
        deliverables=["System Test Suite", "Validation Report"]
    ),
    VnVActivity(
        activity_id="VV-005",
        name="Security Testing",
        description="Penetration testing, vulnerability assessment",
        rigor_levels=[VnVRigorLevel.R5_MAXIMUM, VnVRigorLevel.R4_HIGH, 
                     VnVRigorLevel.R3_STANDARD],
        mandatory=False,
        estimated_duration="1-4 weeks",
        tools=["Security Scanner", "Penetration Testing Tools"],
        deliverables=["Security Assessment Report", "Vulnerability List"]
    ),
    VnVActivity(
        activity_id="VV-006",
        name="Performance Testing",
        description="Load testing, stress testing, scalability validation",
        rigor_levels=[VnVRigorLevel.R5_MAXIMUM, VnVRigorLevel.R4_HIGH, 
                     VnVRigorLevel.R3_STANDARD],
        mandatory=False,
        estimated_duration="1-3 weeks",
        tools=["Load Testing Tool", "Performance Monitor"],
        deliverables=["Performance Test Report", "Benchmark Results"]
    ),
    VnVActivity(
        activity_id="VV-007",
        name="Safety Analysis",
        description="FMEA, FTA, hazard analysis",
        rigor_levels=[VnVRigorLevel.R5_MAXIMUM, VnVRigorLevel.R4_HIGH],
        mandatory=False,
        estimated_duration="2-5 weeks",
        tools=["Safety Analysis Tool", "FMEA Software"],
        deliverables=["Safety Case", "Hazard Log", "FMEA Report"]
    ),
    VnVActivity(
        activity_id="VV-008",
        name="Formal Verification",
        description="Mathematical proof of correctness",
        rigor_levels=[VnVRigorLevel.R5_MAXIMUM],
        mandatory=False,
        estimated_duration="4-12 weeks",
        tools=["Theorem Prover", "Model Checker"],
        deliverables=["Formal Proof", "Verification Report"]
    ),
    VnVActivity(
        activity_id="VV-009",
        name="User Acceptance Testing",
        description="End-user validation of requirements",
        rigor_levels=[VnVRigorLevel.R5_MAXIMUM, VnVRigorLevel.R4_HIGH, 
                     VnVRigorLevel.R3_STANDARD, VnVRigorLevel.R2_BASIC],
        mandatory=True,
        estimated_duration="1-3 weeks",
        tools=["UAT Environment", "Issue Tracker"],
        deliverables=["UAT Sign-off", "User Feedback Report"]
    ),
    VnVActivity(
        activity_id="VV-010",
        name="Regression Testing",
        description="Validate no new defects introduced",
        rigor_levels=[VnVRigorLevel.R5_MAXIMUM, VnVRigorLevel.R4_HIGH, 
                     VnVRigorLevel.R3_STANDARD, VnVRigorLevel.R2_BASIC],
        mandatory=True,
        estimated_duration="0.5-2 weeks",
        tools=["Automated Regression Suite", "CI/CD Pipeline"],
        deliverables=["Regression Test Report"]
    )
]

# ============================================================================
# V&V RIGOR ASSESSOR CLASS
# ============================================================================

class VnVRigorAssessor:
    """
    Determines V&V rigor requirements based on criticality and risk
    """
    
    def __init__(self, system_name: str = "AI System",
                 application_domain: str = 'general',
                 criticality_level: str = 'CL3',
                 criticality_score: float = None,
                 risk_score: float = 50.0,
                 safety_impact: str = 'medium',
                 human_oversight_level: str = 'High Automation',
                 regulatory_requirements: List[str] = None,
                 budget_constraint: str = 'standard',
                 timeline_constraint: str = 'standard'):
        """
        Initialize V&V Rigor Assessor
        
        Parameters:
        -----------
        system_name : str
            Name of the system
        application_domain : str
            'medical', 'automotive', 'aerospace', 'financial', 'general'
        criticality_level : str
            'CL1', 'CL2', 'CL3', 'CL4', 'CL5'
        criticality_score : float
            Numeric criticality score (0-100)
        risk_score : float
            Risk score from 0-100
        safety_impact : str
            'none', 'low', 'medium', 'high', 'critical'
        human_oversight_level : str
            From Human Intervention Module
        regulatory_requirements : List[str]
            Applicable regulations
        budget_constraint : str
            'minimal', 'standard', 'high', 'unlimited'
        timeline_constraint : str
            'aggressive', 'standard', 'relaxed'
        """
        print("="*70)
        print("  V&V RIGOR LEVELS MODULE - PRODUCTION READY")
        print("="*70)
        
        self.system_name = system_name
        self.application_domain = application_domain
        self.criticality_level = criticality_level
        self.criticality_score = criticality_score or self._criticality_to_score(criticality_level)
        self.risk_score = risk_score
        self.safety_impact = safety_impact
        self.human_oversight_level = human_oversight_level
        self.regulatory_requirements = regulatory_requirements or []
        self.budget_constraint = budget_constraint
        self.timeline_constraint = timeline_constraint
        
        # Get domain modifier
        self.domain_modifier = DOMAIN_MODIFIERS.get(application_domain, DOMAIN_MODIFIERS['general'])
        
        # Determine rigor level
        self.rigor_level = self._determine_rigor_level()
        
        # Generate requirements
        self.rigor_requirements = self._generate_rigor_requirements()
        
        # Select activities
        self.selected_activities = self._select_activities()
        
        print(f"\n[INIT] V&V Rigor Assessor ready")
        print(f"[SYSTEM] {system_name}")
        print(f"[DOMAIN] {application_domain.upper()}")
        print(f"[CRITICALITY] {criticality_level} (Score: {self.criticality_score:.0f})")
        print(f"[RISK SCORE] {risk_score:.0f}/100")
        print(f"[RIGOR LEVEL] {self.rigor_level.value}")
    
    def _criticality_to_score(self, level: str) -> float:
        """Convert CL level to numeric severity score per DRDO Table 1 (CL1 Catastrophic = 95, CL5 None = 20)"""
        mapping = {
            'CL1': 95,  # Catastrophic
            'CL2': 80,  # Critical
            'CL3': 60,  # Moderate
            'CL4': 40,  # Minor
            'CL5': 20   # No Safety Effect
        }
        return mapping.get(level.upper(), 50)
    
    def _safety_to_score(self, impact: str) -> float:
        """Convert safety impact to score"""
        mapping = {
            'none': 0,
            'low': 25,
            'medium': 50,
            'high': 75,
            'critical': 100
        }
        return mapping.get(impact.lower(), 50)
    
    def _determine_rigor_level(self) -> VnVRigorLevel:
        """Determine required V&V rigor level"""
        
        # Calculate base level from criticality and risk
        combined_score = (self.criticality_score * 0.6 + self.risk_score * 0.4)
        
        if combined_score >= 85:
            base_level = VnVRigorLevel.R5_MAXIMUM
        elif combined_score >= 70:
            base_level = VnVRigorLevel.R4_HIGH
        elif combined_score >= 50:
            base_level = VnVRigorLevel.R3_STANDARD
        elif combined_score >= 30:
            base_level = VnVRigorLevel.R2_BASIC
        else:
            base_level = VnVRigorLevel.R1_MINIMAL
        
        # Apply domain modifier
        rigor_shift = self.domain_modifier.get('rigor_shift', 0)
        final_level = self._shift_rigor_level(base_level, rigor_shift)
        
        # Ensure minimum rigor for domain
        min_rigor = self.domain_modifier.get('min_rigor', VnVRigorLevel.R1_MINIMAL)
        if self._level_to_numeric(final_level) < self._level_to_numeric(min_rigor):
            final_level = min_rigor
        
        # Safety impact override
        if self.safety_impact == 'critical' and self._level_to_numeric(final_level) < self._level_to_numeric(VnVRigorLevel.R4_HIGH):
            final_level = VnVRigorLevel.R4_HIGH
        
        # Regulatory override
        if any(reg in ['FDA', 'EASA', 'FAA'] for reg in self.regulatory_requirements):
            if self._level_to_numeric(final_level) < self._level_to_numeric(VnVRigorLevel.R4_HIGH):
                final_level = VnVRigorLevel.R4_HIGH
        
        return final_level
    
    def _shift_rigor_level(self, level: VnVRigorLevel, shift: int) -> VnVRigorLevel:
        """Shift rigor level up or down"""
        levels = [VnVRigorLevel.R1_MINIMAL, VnVRigorLevel.R2_BASIC, 
                  VnVRigorLevel.R3_STANDARD, VnVRigorLevel.R4_HIGH, 
                  VnVRigorLevel.R5_MAXIMUM]
        
        current_idx = levels.index(level)
        new_idx = max(0, min(len(levels) - 1, current_idx + shift))
        return levels[new_idx]
    
    def _level_to_numeric(self, level: VnVRigorLevel) -> int:
        """Convert rigor level to numeric"""
        mapping = {
            VnVRigorLevel.R1_MINIMAL: 1,
            VnVRigorLevel.R2_BASIC: 2,
            VnVRigorLevel.R3_STANDARD: 3,
            VnVRigorLevel.R4_HIGH: 4,
            VnVRigorLevel.R5_MAXIMUM: 5
        }
        return mapping.get(level, 3)
    
    def _generate_rigor_requirements(self) -> VnVRequirement:
        """Generate detailed V&V requirements"""
        
        # Requirements based on rigor level
        if self.rigor_level == VnVRigorLevel.R5_MAXIMUM:
            return VnVRequirement(
                level=self.rigor_level,
                testing_requirements=[
                    "100% code coverage required",
                    "Formal verification of critical components",
                    "Independent V&V team",
                    "Exhaustive edge case testing",
                    "Fault injection testing",
                    "Long-duration stability testing"
                ],
                documentation_requirements=[
                    "Complete V&V plan",
                    "Formal traceability matrix",
                    "Safety case document",
                    "Independent audit report",
                    "Certification package"
                ],
                review_requirements=[
                    "Independent technical review",
                    "Safety board review",
                    "Management review",
                    "External audit"
                ],
                tools_required=[
                    "Formal verification tools",
                    "Static analysis tools",
                    "Coverage measurement tools",
                    "Requirements management system"
                ],
                acceptance_criteria=[
                    "All requirements verified",
                    "Zero critical/high defects",
                    "Independent sign-off obtained",
                    "Safety case approved"
                ],
                effort_estimate=self.rigor_level.get_effort(),
                independence_level=self.rigor_level.get_independence(),
                deliverables=[
                    "V&V Report",
                    "Safety Case",
                    "Traceability Matrix",
                    "Audit Report",
                    "Certification Package"
                ]
            )
        
        elif self.rigor_level == VnVRigorLevel.R4_HIGH:
            return VnVRequirement(
                level=self.rigor_level,
                testing_requirements=[
                    ">90% code coverage",
                    "Comprehensive integration testing",
                    "Security penetration testing",
                    "Performance and load testing",
                    "Regression test suite"
                ],
                documentation_requirements=[
                    "V&V plan",
                    "Test specifications",
                    "Test reports",
                    "Defect tracking report"
                ],
                review_requirements=[
                    "Peer review of test plans",
                    "Technical review",
                    "Management review"
                ],
                tools_required=[
                    "Test automation framework",
                    "Security scanning tools",
                    "Performance testing tools",
                    "Defect tracking system"
                ],
                acceptance_criteria=[
                    "All test cases executed",
                    "No high severity defects",
                    "Performance requirements met",
                    "Security requirements met"
                ],
                effort_estimate=self.rigor_level.get_effort(),
                independence_level=self.rigor_level.get_independence(),
                deliverables=[
                    "Test Plan",
                    "Test Reports",
                    "Defect Report",
                    "V&V Summary"
                ]
            )
        
        elif self.rigor_level == VnVRigorLevel.R3_STANDARD:
            return VnVRequirement(
                level=self.rigor_level,
                testing_requirements=[
                    ">70% code coverage",
                    "Unit and integration testing",
                    "Basic security testing",
                    "Regression testing"
                ],
                documentation_requirements=[
                    "Test plan",
                    "Test cases",
                    "Test summary report"
                ],
                review_requirements=[
                    "Peer review of test results",
                    "Technical review"
                ],
                tools_required=[
                    "Unit test framework",
                    "Integration test framework",
                    "Defect tracking"
                ],
                acceptance_criteria=[
                    "All test cases passed",
                    "No critical defects",
                    "Functional requirements met"
                ],
                effort_estimate=self.rigor_level.get_effort(),
                independence_level=self.rigor_level.get_independence(),
                deliverables=[
                    "Test Plan",
                    "Test Results",
                    "Defect Log"
                ]
            )
        
        elif self.rigor_level == VnVRigorLevel.R2_BASIC:
            return VnVRequirement(
                level=self.rigor_level,
                testing_requirements=[
                    ">50% code coverage",
                    "Basic unit testing",
                    "Smoke testing"
                ],
                documentation_requirements=[
                    "Basic test cases",
                    "Test results summary"
                ],
                review_requirements=[
                    "Developer self-review"
                ],
                tools_required=[
                    "Unit test framework"
                ],
                acceptance_criteria=[
                    "Critical functionality works",
                    "No major crashes"
                ],
                effort_estimate=self.rigor_level.get_effort(),
                independence_level=self.rigor_level.get_independence(),
                deliverables=[
                    "Test Results",
                    "Known Issues List"
                ]
            )
        
        else:  # R1_MINIMAL
            return VnVRequirement(
                level=self.rigor_level,
                testing_requirements=[
                    "Basic smoke testing",
                    "Manual verification"
                ],
                documentation_requirements=[
                    "Simple test checklist"
                ],
                review_requirements=[],
                tools_required=[],
                acceptance_criteria=[
                    "System runs without crashing"
                ],
                effort_estimate=self.rigor_level.get_effort(),
                independence_level=self.rigor_level.get_independence(),
                deliverables=[
                    "Basic Test Confirmation"
                ]
            )
    
    def _select_activities(self) -> List[VnVActivity]:
        """Select appropriate V&V activities for rigor level"""
        selected = []
        rigor_numeric = self._level_to_numeric(self.rigor_level)
        
        for activity in VnV_ACTIVITIES:
            # Check if activity supports this rigor level
            activity_rigor_numeric = max(self._level_to_numeric(rl) for rl in activity.rigor_levels)
            if activity_rigor_numeric >= rigor_numeric:
                selected.append(activity)
        
        return selected
    
    # ========================================================================
    # RESOURCE ESTIMATION
    # ========================================================================
    
    def estimate_resources(self) -> Dict[str, Any]:
        """Estimate resources needed for V&V"""
        
        rigor_numeric = self._level_to_numeric(self.rigor_level)
        
        # Base effort multipliers
        effort_multipliers = {
            5: 1.0,   # R5 is baseline
            4: 0.7,
            3: 0.4,
            2: 0.15,
            1: 0.05
        }
        
        base_effort_hours = 500  # Base effort for R5
        estimated_hours = base_effort_hours * effort_multipliers.get(rigor_numeric, 0.4)
        
        # Adjust for domain
        domain_multipliers = {
            'aerospace': 1.5,
            'medical': 1.3,
            'automotive': 1.2,
            'financial': 1.1,
            'general': 1.0
        }
        domain_mult = domain_multipliers.get(self.application_domain, 1.0)
        estimated_hours *= domain_mult
        
        # Adjust for timeline
        timeline_multipliers = {
            'aggressive': 1.5,  # More people needed
            'standard': 1.0,
            'relaxed': 0.8
        }
        timeline_mult = timeline_multipliers.get(self.timeline_constraint, 1.0)
        estimated_hours *= timeline_mult
        
        # Calculate team size
        weeks = 4 if self.timeline_constraint == 'standard' else 2 if self.timeline_constraint == 'aggressive' else 8
        team_size = max(1, int(estimated_hours / (weeks * 40)))
        
        return {
            'estimated_hours': int(estimated_hours),
            'estimated_weeks': weeks,
            'recommended_team_size': team_size,
            'effort_level': self.rigor_level.get_effort(),
            'independence_level': self.rigor_level.get_independence()
        }
    
    # ========================================================================
    # REPORTING AND VISUALIZATION
    # ========================================================================
    
    def generate_report(self) -> Dict[str, Any]:
        """Generate comprehensive V&V rigor report"""
        
        print("\n" + "="*70)
        print("  V&V RIGOR ASSESSMENT REPORT")
        print("="*70)
        
        resources = self.estimate_resources()
        
        print(f"\n[SYSTEM INFORMATION]")
        print(f"   System Name: {self.system_name}")
        print(f"   Domain: {self.application_domain.upper()}")
        print(f"   Criticality Level: {self.criticality_level} (Score: {self.criticality_score:.0f})")
        print(f"   Risk Score: {self.risk_score:.0f}/100")
        print(f"   Safety Impact: {self.safety_impact.upper()}")
        
        print(f"\n[RIGOR DETERMINATION]")
        print(f"   Assigned Rigor Level: {self.rigor_level.value}")
        print(f"   Independence: {self.rigor_level.get_independence()}")
        print(f"   Effort Estimate: {self.rigor_level.get_effort()}")
        
        print(f"\n[TESTING REQUIREMENTS]")
        for req in self.rigor_requirements.testing_requirements:
            print(f"   • {req}")
        
        print(f"\n[DOCUMENTATION REQUIREMENTS]")
        for doc in self.rigor_requirements.documentation_requirements:
            print(f"   • {doc}")
        
        print(f"\n[REVIEW REQUIREMENTS]")
        for review in self.rigor_requirements.review_requirements:
            print(f"   • {review}")
        
        print(f"\n[RESOURCE ESTIMATES]")
        print(f"   Estimated Hours: {resources['estimated_hours']} hours")
        print(f"   Estimated Weeks: {resources['estimated_weeks']} weeks")
        print(f"   Recommended Team Size: {resources['recommended_team_size']} people")
        
        print(f"\n[SELECTED V&V ACTIVITIES]")
        for activity in self.selected_activities:
            print(f"   • {activity.name} ({activity.estimated_duration})")
        
        print(f"\n[DELIVERABLES]")
        for deliverable in self.rigor_requirements.deliverables:
            print(f"   • {deliverable}")
        
        # Deployment recommendation
        print(f"\n[DEPLOYMENT RECOMMENDATION]")
        if self.rigor_level in [VnVRigorLevel.R5_MAXIMUM, VnVRigorLevel.R4_HIGH]:
            print("   ⚠️ HIGH RIGOR REQUIRED - Extensive V&V needed before deployment")
            print("   → Independent V&V team required")
            print("   → Formal certification may be needed")
        elif self.rigor_level == VnVRigorLevel.R3_STANDARD:
            print("   ✅ STANDARD RIGOR - Standard V&V sufficient")
            print("   → Proceed with standard testing processes")
        else:
            print("   ✅ LOW RIGOR - Minimal V&V sufficient")
            print("   → Basic testing and documentation sufficient")
        
        # Save report
        self._save_report(resources)
        
        # Create dashboard
        self._create_dashboard(resources)
        
        return {
            'rigor_level': self.rigor_level,
            'requirements': self.rigor_requirements,
            'activities': self.selected_activities,
            'resources': resources
        }
    
    def _save_report(self, resources: Dict):
        """Save V&V rigor report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"vnv_rigor_report_{self.system_name.replace(' ', '_')}_{timestamp}.txt"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("V&V RIGOR ASSESSMENT REPORT\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"System: {self.system_name}\n")
            f.write(f"Domain: {self.application_domain.upper()}\n")
            f.write("="*70 + "\n\n")
            
            f.write("RIGOR DETERMINATION:\n")
            f.write(f"  Level: {self.rigor_level.value}\n")
            f.write(f"  Independence: {self.rigor_level.get_independence()}\n")
            f.write(f"  Effort: {self.rigor_level.get_effort()}\n\n")
            
            f.write("TESTING REQUIREMENTS:\n")
            for req in self.rigor_requirements.testing_requirements:
                f.write(f"  • {req}\n")
            
            f.write("\nDOCUMENTATION REQUIREMENTS:\n")
            for doc in self.rigor_requirements.documentation_requirements:
                f.write(f"  • {doc}\n")
            
            f.write("\nV&V ACTIVITIES:\n")
            for activity in self.selected_activities:
                f.write(f"  • {activity.name}: {activity.estimated_duration}\n")
            
            f.write("\nRESOURCE ESTIMATES:\n")
            f.write(f"  Hours: {resources['estimated_hours']}\n")
            f.write(f"  Weeks: {resources['estimated_weeks']}\n")
            f.write(f"  Team Size: {resources['recommended_team_size']}\n")
        
        print(f"\n[SAVED] Report: '{filename}'")
    
    def _create_dashboard(self, resources: Dict):
        """Create V&V rigor dashboard"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            
            # 1. Rigor level gauge
            ax = axes[0, 0]
            levels = ['R1', 'R2', 'R3', 'R4', 'R5']
            level_scores = [1, 2, 3, 4, 5]
            current_score = self._level_to_numeric(self.rigor_level)
            colors = ['#90EE90', '#FFD700', '#FFA500', '#DC143C', '#8B0000']
            
            for i, (level, score, color) in enumerate(zip(levels, level_scores, colors)):
                if current_score >= score:
                    ax.barh(0, 1, left=score-1, color=color, height=0.5, alpha=0.7)
            
            ax.barh(0, 1, left=current_score-1, color='darkblue', height=0.3, alpha=0.8,
                   label=f'Current: {self.rigor_level.value}')
            ax.set_xlim(0, 5)
            ax.set_yticks([])
            ax.set_xticks([0.5, 1.5, 2.5, 3.5, 4.5])
            ax.set_xticklabels(levels)
            ax.set_title('V&V Rigor Level')
            ax.legend(loc='lower right')
            
            # 2. Resource distribution
            ax = axes[0, 1]
            testing_hours = resources['estimated_hours'] * 0.4
            doc_hours = resources['estimated_hours'] * 0.2
            review_hours = resources['estimated_hours'] * 0.2
            management_hours = resources['estimated_hours'] * 0.2
            
            categories = ['Testing', 'Documentation', 'Reviews', 'Management']
            hours = [testing_hours, doc_hours, review_hours, management_hours]
            colors = ['#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
            ax.pie(hours, labels=categories, autopct='%1.0f%%', colors=colors)
            ax.set_title(f'Resource Distribution ({resources["estimated_hours"]} hours)')
            
            # 3. Activity timeline
            ax = axes[1, 0]
            activities = [a.name[:20] for a in self.selected_activities[:6]]
            durations = [int(a.estimated_duration.split('-')[0].split()[0]) for a in self.selected_activities[:6]]
            colors = ['#FF6B6B' if d > 4 else '#4ECDC4' if d > 2 else '#90EE90' for d in durations]
            bars = ax.barh(activities, durations, color=colors)
            ax.set_xlabel('Duration (weeks)')
            ax.set_title('V&V Activity Durations')
            for bar, duration in zip(bars, durations):
                ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2,
                       f'{duration}w', va='center')
            
            # 4. Rigor comparison by domain
            ax = axes[1, 1]
            domains = ['Aerospace', 'Medical', 'Automotive', 'Financial', 'General']
            typical_rigor = [5, 4, 4, 3, 2]
            current_rigor = self._level_to_numeric(self.rigor_level)
            
            colors = ['red' if r > current_rigor else 'green' for r in typical_rigor]
            bars = ax.bar(domains, typical_rigor, color=colors, alpha=0.6)
            ax.axhline(y=current_rigor, color='blue', linestyle='--', 
                      label=f'Your Rigor: R{current_rigor}')
            ax.set_ylabel('Rigor Level (1-5)')
            ax.set_title('Industry Benchmark Comparison')
            ax.set_ylim(0, 5.5)
            ax.legend()
            for bar, rigor in zip(bars, typical_rigor):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                       f'R{rigor}', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig(f'vnv_rigor_dashboard_{self.system_name.replace(" ", "_")}.png', dpi=150, bbox_inches='tight')
            print(f"[PLOT] Dashboard saved: 'vnv_rigor_dashboard_{self.system_name.replace(' ', '_')}.png'")
            plt.close()
            
        except Exception as e:
            print(f"[WARNING] Dashboard creation failed: {e}")
    
    def determine_rigor_level(self) -> Tuple[VnVRigorLevel, VnVRequirement]:
        """
        Main method to determine V&V rigor level
        """
        print("\n" + "🔬"*35)
        print("  DETERMINING V&V RIGOR REQUIREMENTS")
        print("🔬"*35)
        
        report = self.generate_report()
        
        print("\n" + "🔬"*35)
        print("  ASSESSMENT COMPLETE")
        print("🔬"*35)
        
        return self.rigor_level, self.rigor_requirements


# ============================================================================
# QUICK START EXAMPLES
# ============================================================================

def medical_device_example():
    """Medical device V&V rigor example"""
    print("\n" + "="*70)
    print("  MEDICAL DEVICE EXAMPLE")
    print("="*70)
    
    assessor = VnVRigorAssessor(
        system_name="Pacemaker Monitor",
        application_domain='medical',
        criticality_level='CL5',
        criticality_score=95,
        risk_score=85,
        safety_impact='critical',
        human_oversight_level='Manual Control',
        regulatory_requirements=['FDA', 'MDR'],
        budget_constraint='high',
        timeline_constraint='standard'
    )
    
    level, requirements = assessor.determine_rigor_level()
    
    return assessor


def autonomous_vehicle_example():
    """Autonomous vehicle V&V rigor example"""
    print("\n" + "="*70)
    print("  AUTONOMOUS VEHICLE EXAMPLE")
    print("="*70)
    
    assessor = VnVRigorAssessor(
        system_name="Autonomous Driving Stack",
        application_domain='automotive',
        criticality_level='CL4',
        criticality_score=80,
        risk_score=75,
        safety_impact='high',
        human_oversight_level='Partial Automation',
        regulatory_requirements=['ISO 26262', 'UN R157'],
        budget_constraint='high',
        timeline_constraint='standard'
    )
    
    level, requirements = assessor.determine_rigor_level()
    
    return assessor


def financial_system_example():
    """Financial system V&V rigor example"""
    print("\n" + "="*70)
    print("  FINANCIAL SYSTEM EXAMPLE")
    print("="*70)
    
    assessor = VnVRigorAssessor(
        system_name="Trading Platform",
        application_domain='financial',
        criticality_level='CL3',
        criticality_score=60,
        risk_score=55,
        safety_impact='low',
        human_oversight_level='High Automation',
        regulatory_requirements=['SOX', 'PCI-DSS'],
        budget_constraint='standard',
        timeline_constraint='aggressive'
    )
    
    level, requirements = assessor.determine_rigor_level()
    
    return assessor


def general_application_example():
    """General application V&V rigor example"""
    print("\n" + "="*70)
    print("  GENERAL APPLICATION EXAMPLE")
    print("="*70)
    
    assessor = VnVRigorAssessor(
        system_name="Recommendation Engine",
        application_domain='general',
        criticality_level='CL2',
        criticality_score=40,
        risk_score=30,
        safety_impact='none',
        human_oversight_level='Full Automation',
        budget_constraint='minimal',
        timeline_constraint='aggressive'
    )
    
    level, requirements = assessor.determine_rigor_level()
    
    return assessor


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════════════════╗
║                    V&V RIGOR LEVELS MODULE                            ║
║                                                                        ║
║  Rigor Levels (R1-R5):                                                ║
║  🔬 R5 - Maximum Rigor: Formal methods, independent V&V              ║
║  🔬 R4 - High Rigor: Comprehensive testing, third-party review       ║
║  🔬 R3 - Standard Rigor: Standard testing, peer review               ║
║  🔬 R2 - Basic Rigor: Basic testing, documentation review            ║
║  🔬 R1 - Minimal Rigor: Minimal testing, self-certification          ║
║                                                                        ║
║  Assessment Factors:                                                  ║
║  ✓ Criticality Level (CL1-CL5)                                       ║
║  ✓ Risk Score (0-100)                                                 ║
║  ✓ Safety Impact                                                      ║
║  ✓ Domain Requirements                                                ║
║  ✓ Regulatory Requirements                                            ║
╚═══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Run examples
    medical_device_example()
    print("\n" + "-"*70 + "\n")
    autonomous_vehicle_example()
    print("\n" + "-"*70 + "\n")
    financial_system_example()
    print("\n" + "-"*70 + "\n")
    general_application_example()
    
    print("\n" + "="*70)
    print("  PRODUCTION USAGE GUIDE")
    print("="*70)
    print("""
    1. Basic V&V rigor assessment:
       from vnv_rigor_assessor import VnVRigorAssessor
       
       assessor = VnVRigorAssessor(
           system_name="Your System",
           application_domain='medical',  # or 'automotive', 'aerospace', 'financial', 'general'
           criticality_level='CL4',       # CL1-CL5
           risk_score=75,                 # 0-100
           safety_impact='high',          # none, low, medium, high, critical
           regulatory_requirements=['FDA', 'ISO 26262']
       )
       
       level, requirements = assessor.determine_rigor_level()
    
    2. Get V&V requirements:
       print(f"Rigor Level: {level.value}")
       print(f"Testing: {requirements.testing_requirements}")
       print(f"Documentation: {requirements.documentation_requirements}")
    
    3. Review outputs:
       - vnv_rigor_report_*.txt - Detailed report
       - vnv_rigor_dashboard_*.png - Visual dashboard
    """)
    
    print("\n[SUCCESS] V&V Rigor Levels Module ready for production use!")
