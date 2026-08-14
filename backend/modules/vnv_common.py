"""
================================================================================
V&V COMMON TYPES - SHARED MODULE
================================================================================
Purpose: Shared data structures for standardized module communication

Provides:
- ModuleResult: Standardized return type for all V&V modules
- VnVConfig: Common configuration shared across all modules

Usage:
    from vnv_common import ModuleResult, VnVConfig
================================================================================
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
from datetime import datetime
from enum import Enum


# ============================================================================
# SHARED ENUMS
# ============================================================================

class ReadinessLevel(Enum):
    """Standardized deployment readiness levels"""
    READY = "READY"
    READY_WITH_MONITORING = "READY_WITH_MONITORING"
    NEEDS_IMPROVEMENT = "NEEDS_IMPROVEMENT"
    NOT_READY = "NOT_READY"
    ERROR = "ERROR"

    @staticmethod
    def from_score(score: float) -> 'ReadinessLevel':
        """Determine readiness level from a 0-100 score"""
        if score >= 85:
            return ReadinessLevel.READY
        elif score >= 70:
            return ReadinessLevel.READY_WITH_MONITORING
        elif score >= 50:
            return ReadinessLevel.NEEDS_IMPROVEMENT
        else:
            return ReadinessLevel.NOT_READY


# ============================================================================
# MODULE RESULT DATACLASS
# ============================================================================

@dataclass
class ModuleResult:
    """
    Standardized return type for all V&V modules.
    
    Every module should return a ModuleResult from its main run method,
    enabling the orchestrator to uniformly process results.
    
    Attributes:
    -----------
    module_name : str
        Human-readable name of the module
    score : float
        Overall score from 0-100
    readiness : ReadinessLevel
        Deployment readiness assessment
    summary : str
        One-line summary of the assessment
    details : Dict[str, Any]
        Module-specific detailed results (scores, metrics, etc.)
    anomalies : List[Dict[str, str]]
        List of issues found, each with 'severity', 'message', 'recommendation'
    recommendations : List[str]
        Actionable recommendations
    artifacts : List[str]
        Paths to generated files (reports, plots, etc.)
    execution_time_seconds : float
        Time taken to run the module
    timestamp : str
        ISO timestamp of when the assessment was run
    error : Optional[str]
        Error message if the module failed
    """
    module_name: str
    score: float = 0.0
    readiness: ReadinessLevel = ReadinessLevel.ERROR
    summary: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    anomalies: List[Dict[str, str]] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    artifacts: List[str] = field(default_factory=list)
    execution_time_seconds: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    error: Optional[str] = None

    @property
    def passed(self) -> bool:
        """Whether the module passed (score >= 50 and no error)"""
        return self.error is None and self.score >= 50.0

    @property
    def critical_anomalies(self) -> List[Dict[str, str]]:
        """Get only critical/high severity anomalies"""
        return [a for a in self.anomalies 
                if a.get('severity', '').upper() in ('CRITICAL', 'HIGH', 'BLOCKER')]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            'module_name': self.module_name,
            'score': self.score,
            'readiness': self.readiness.value,
            'summary': self.summary,
            'details': self.details,
            'anomalies': self.anomalies,
            'recommendations': self.recommendations,
            'artifacts': self.artifacts,
            'execution_time_seconds': self.execution_time_seconds,
            'timestamp': self.timestamp,
            'error': self.error,
            'passed': self.passed
        }


# ============================================================================
# V&V CONFIGURATION
# ============================================================================

@dataclass
class VnVConfig:
    """
    Common configuration shared across all V&V modules.
    
    Parameters:
    -----------
    system_name : str
        Name of the AI system under test
    application_domain : str
        Domain: 'medical', 'automotive', 'aerospace', 'financial', 'general'
    output_dir : str
        Directory for all generated reports and artifacts
    criticality_level : str
        'CL1' through 'CL5'
    safety_level : str
        'none', 'low', 'medium', 'high', 'critical'
    security_level : str
        'basic', 'standard', 'high', 'critical'
    verbose : bool
        Whether to print detailed console output
    """
    system_name: str = "AI System"
    application_domain: str = "general"
    output_dir: str = "./vnv_reports"
    criticality_level: str = "CL3"
    ai_module_criticality: str = "AICL_M"
    safety_level: str = "standard"
    security_level: str = "standard"
    verbose: bool = True
    
    # Dynamic runtime parameters. Defaults to the Indian Airlines model.
    # The API server overrides these with absolute paths for uploaded systems.
    model_path: str = "../data/airline_delay_model.joblib"
    dataset_path: str = "../data/airline_test_data.csv"
    target_column: str = "flight_delay_risk"

    def __post_init__(self):
        """Create output directory if it doesn't exist and ensure absolute paths"""
        if self.model_path and not os.path.isabs(self.model_path) and os.path.exists(self.model_path):
            self.model_path = os.path.abspath(self.model_path)
        if self.dataset_path and not os.path.isabs(self.dataset_path) and os.path.exists(self.dataset_path):
            self.dataset_path = os.path.abspath(self.dataset_path)
        if self.output_dir and not os.path.isabs(self.output_dir):
            self.output_dir = os.path.abspath(self.output_dir)
        os.makedirs(self.output_dir, exist_ok=True)

    def get_report_path(self, module_name: str, extension: str = "txt") -> str:
        """Get a standardized report file path for a module"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = module_name.replace(" ", "_").lower()
        return os.path.join(self.output_dir, f"{safe_name}_report_{timestamp}.{extension}")

    def get_plot_path(self, module_name: str, plot_name: str = "dashboard") -> str:
        """Get a standardized plot file path for a module"""
        safe_name = module_name.replace(" ", "_").lower()
        return os.path.join(self.output_dir, f"{safe_name}_{plot_name}.png")
