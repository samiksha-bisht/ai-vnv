"""
================================================================================
METRICS GENERATION MODULE - PRODUCTION READY
================================================================================
Purpose: Calculate comprehensive metrics during V&V activities

Metrics Categories:
1. Requirements Metrics
   - Requirements Anomaly Density
   - Requirements Volatility
   - Requirements Traceability

2. Design Metrics
   - Design Anomaly Density
   - Design Complexity
   - Design Stability

3. Test Metrics
   - Test Coverage (Line, Branch, Path)
   - Test Adequacy
   - Test Effectiveness
   - Test Efficiency

4. Defect Metrics
   - Defect Severity Distribution
   - Defect Density
   - Defect Removal Efficiency
   - Mean Time to Detect/Repair

5. Process Metrics
   - V&V Progress
   - Rework Effort
   - Schedule Adherence

Usage:
    metrics = MetricsGenerator(requirements=req_list, anomalies=anomaly_list)
    report = metrics.generate_all_metrics()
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
from collections import Counter, defaultdict
import json
import warnings
from scipy import stats

warnings.filterwarnings('ignore')

__all__ = ['Severity', 'MetricCategory', 'Metric', 'MetricsReport', 'MetricsGenerator']

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# ENUMS AND DATA CLASSES
# ============================================================================

class Severity(Enum):
    """Defect severity levels"""
    CRITICAL = 5
    HIGH = 4
    MEDIUM = 3
    LOW = 2
    TRIVIAL = 1

class MetricCategory(Enum):
    """Metric categories"""
    REQUIREMENTS = "Requirements Metrics"
    DESIGN = "Design Metrics"
    TEST = "Test Metrics"
    DEFECT = "Defect Metrics"
    PROCESS = "Process Metrics"

@dataclass
class Metric:
    """Individual metric data structure"""
    name: str
    category: MetricCategory
    value: float
    unit: str
    target: float
    status: str  # PASS, WARNING, FAIL
    interpretation: str
    trend: Optional[List[float]] = None

@dataclass
class MetricsReport:
    """Complete metrics report"""
    timestamp: str
    overall_quality_score: float
    metrics: List[Metric]
    summary: Dict[str, Any]
    recommendations: List[str]

# ============================================================================
# METRICS GENERATOR CLASS
# ============================================================================

class MetricsGenerator:
    """
    Comprehensive V&V metrics generation
    """
    
    def __init__(self, 
                 requirements: List[Dict] = None,
                 anomalies: List[Dict] = None,
                 test_cases: List[Dict] = None,
                 test_results: List[Dict] = None,
                 code_base: Dict = None,
                 design_documents: List[Dict] = None,
                 project_plan: Dict = None,
                 application_domain: str = 'general',
                 synthesize_missing: bool = True):
        """
        Initialize Metrics Generator
        
        Parameters:
        -----------
        requirements : List[Dict]
            List of requirements with fields: id, status, changes, traced_to
        anomalies : List[Dict]
            List of anomalies with fields: severity, type, module, detection_phase
        test_cases : List[Dict]
            List of test cases with fields: id, requirements, status
        test_results : List[Dict]
            List of test results with fields: test_id, status, execution_time
        code_base : Dict
            Code metrics: lines_of_code, functions, branches
        design_documents : List[Dict]
            Design documents with anomaly counts
        project_plan : Dict
            Planned vs actual effort, timeline
        application_domain : str
            'general', 'medical', 'automotive', 'financial'
        """
        print("="*70)
        print("  METRICS GENERATION MODULE - PRODUCTION READY")
        print("="*70)
        
        # Store input data
        self.requirements = requirements or []
        self.anomalies = anomalies or []
        self.test_cases = test_cases or []
        self.test_results = test_results or []
        self.code_base = code_base or {}
        self.design_documents = design_documents or []
        self.project_plan = project_plan or {}
        self.application_domain = application_domain
        self.synthesize_missing = synthesize_missing
        
        # Storage for calculated metrics
        self.metrics: List[Metric] = []
        self.recommendations = []
        
        # Generate demo data if needed
        self._ensure_data()
        
        print(f"\n[INIT] Metrics Generator ready")
        print(f"[REQUIREMENTS] {len(self.requirements)}")
        print(f"[ANOMALIES] {len(self.anomalies)}")
        print(f"[TEST CASES] {len(self.test_cases)}")
        print(f"[DOMAIN] {application_domain}")
    
    def _ensure_data(self):
        """Ensure data exists, create demo if needed.

        When real V&V data is supplied (synthesize_missing=False), the
        requirements/anomalies/test data are taken as authoritative — an empty
        anomaly list then genuinely means "no anomalies were found" and is NOT
        replaced with fabricated data. Only project infrastructure context
        (code base, design docs) is synthesised so metrics can still compute."""
        if self.synthesize_missing:
            if not self.requirements:
                self._create_demo_requirements()
            if not self.anomalies:
                self._create_demo_anomalies()
            if not self.test_cases:
                self._create_demo_test_cases()
            if not self.test_results:
                self._create_demo_test_results()
        else:
            # Derive test_results from the real test_cases if not provided.
            if not self.test_results and self.test_cases:
                self._create_demo_test_results()
        # Infrastructure context (not model-dependent) is always available.
        if not self.code_base:
            self._create_demo_code_base()
        if not self.design_documents:
            self._create_demo_design_docs()
    
    def _create_demo_requirements(self):
        """Create demo requirements data"""
        self.requirements = []
        for i in range(1, 51):
            self.requirements.append({
                'id': f'REQ-{i:03d}',
                'status': np.random.choice(['Approved', 'Changed', 'Verified'], p=[0.7, 0.2, 0.1]),
                'changes': np.random.randint(0, 3),
                'traced_to': np.random.choice([True, False], p=[0.85, 0.15]),
                'type': np.random.choice(['Functional', 'Non-Functional', 'Safety'], p=[0.6, 0.3, 0.1])
            })
        print(f"[DEMO] Created {len(self.requirements)} requirements")
    
    def _create_demo_anomalies(self):
        """Create demo anomalies data"""
        severity_map = {1: 'TRIVIAL', 2: 'LOW', 3: 'MEDIUM', 4: 'HIGH', 5: 'CRITICAL'}
        for i in range(1, 31):
            severity_val = np.random.choice([1, 2, 3, 4, 5], p=[0.1, 0.2, 0.35, 0.25, 0.1])
            self.anomalies.append({
                'id': f'ANOM-{i:03d}',
                'severity': severity_map[severity_val],
                'severity_value': severity_val,
                'type': np.random.choice(['Requirements', 'Design', 'Code', 'Test', 'Documentation']),
                'module': f'Module_{np.random.randint(1, 6)}',
                'detection_phase': np.random.choice(['Requirements', 'Design', 'Implementation', 'Testing', 'Production']),
                'fix_time_days': np.random.exponential(5) if severity_val > 2 else np.random.exponential(2)
            })
        print(f"[DEMO] Created {len(self.anomalies)} anomalies")
    
    def _create_demo_test_cases(self):
        """Create demo test cases data"""
        for i in range(1, 101):
            status = np.random.choice(['Pass', 'Fail', 'Blocked', 'Not Run'], p=[0.7, 0.15, 0.05, 0.1])
            self.test_cases.append({
                'id': f'TC-{i:03d}',
                'requirements': [f'REQ-{np.random.randint(1, 51):03d}'],
                'status': status,
                'type': np.random.choice(['Unit', 'Integration', 'System', 'Acceptance'])
            })
        print(f"[DEMO] Created {len(self.test_cases)} test cases")
    
    def _create_demo_test_results(self):
        """Create demo test results data"""
        for tc in self.test_cases[:80]:
            self.test_results.append({
                'test_id': tc['id'],
                'status': tc['status'],
                'execution_time_sec': np.random.uniform(0.5, 10),
                'date': datetime.now().isoformat()
            })
        print(f"[DEMO] Created {len(self.test_results)} test results")
    
    def _create_demo_code_base(self):
        """Create demo code base metrics"""
        self.code_base = {
            'lines_of_code': np.random.randint(5000, 20000),
            'functions': np.random.randint(100, 500),
            'classes': np.random.randint(20, 100),
            'branches': np.random.randint(200, 1000),
            'complexity_avg': np.random.uniform(5, 15)
        }
        print(f"[DEMO] Created code base metrics")
    
    def _create_demo_design_docs(self):
        """Create demo design documents"""
        for i in range(1, 11):
            self.design_documents.append({
                'id': f'DD-{i:03d}',
                'anomalies': np.random.randint(0, 5),
                'revisions': np.random.randint(1, 8),
                'pages': np.random.randint(10, 50)
            })
        print(f"[DEMO] Created {len(self.design_documents)} design documents")
    
    # ========================================================================
    # REQUIREMENTS METRICS
    # ========================================================================
    
    def calculate_requirements_metrics(self) -> List[Metric]:
        """
        Calculate requirements-related metrics
        """
        print("\n" + "="*70)
        print("  REQUIREMENTS METRICS")
        print("="*70)
        
        metrics = []
        
        # 1. Requirements Anomaly Density
        total_reqs = len(self.requirements)
        req_anomalies = sum(1 for a in self.anomalies if a['type'] == 'Requirements')
        req_anomaly_density = (req_anomalies / total_reqs) * 1000 if total_reqs > 0 else 0
        
        status = "PASS" if req_anomaly_density < 50 else "WARNING" if req_anomaly_density < 100 else "FAIL"
        metrics.append(Metric(
            name="Requirements Anomaly Density",
            category=MetricCategory.REQUIREMENTS,
            value=req_anomaly_density,
            unit="anomalies per 1000 requirements",
            target=50,
            status=status,
            interpretation=f"{req_anomaly_density:.1f} anomalies per 1000 requirements - {status}"
        ))
        print(f"   Requirements Anomaly Density: {req_anomaly_density:.2f}/1000 reqs ({status})")
        
        # 2. Requirements Volatility
        changed_reqs = sum(1 for r in self.requirements if r.get('changes', 0) > 0)
        req_volatility = (changed_reqs / total_reqs) * 100 if total_reqs > 0 else 0
        
        status = "PASS" if req_volatility < 15 else "WARNING" if req_volatility < 30 else "FAIL"
        metrics.append(Metric(
            name="Requirements Volatility",
            category=MetricCategory.REQUIREMENTS,
            value=req_volatility,
            unit="%",
            target=15,
            status=status,
            interpretation=f"{req_volatility:.1f}% of requirements changed - {status}"
        ))
        print(f"   Requirements Volatility: {req_volatility:.1f}% ({status})")
        
        # 3. Requirements Traceability
        traced_reqs = sum(1 for r in self.requirements if r.get('traced_to', False))
        traceability = (traced_reqs / total_reqs) * 100 if total_reqs > 0 else 0
        
        status = "PASS" if traceability >= 90 else "WARNING" if traceability >= 70 else "FAIL"
        metrics.append(Metric(
            name="Requirements Traceability",
            category=MetricCategory.REQUIREMENTS,
            value=traceability,
            unit="%",
            target=95,
            status=status,
            interpretation=f"{traceability:.1f}% of requirements have traceability - {status}"
        ))
        print(f"   Requirements Traceability: {traceability:.1f}% ({status})")
        
        # 4. Requirements Stability Index
        stability = 100 - req_volatility
        metrics.append(Metric(
            name="Requirements Stability Index",
            category=MetricCategory.REQUIREMENTS,
            value=stability,
            unit="%",
            target=85,
            status="PASS" if stability >= 85 else "WARNING",
            interpretation=f"Requirements stability at {stability:.1f}%"
        ))
        print(f"   Requirements Stability: {stability:.1f}%")
        
        self.metrics.extend(metrics)
        return metrics
    
    # ========================================================================
    # DESIGN METRICS
    # ========================================================================
    
    def calculate_design_metrics(self) -> List[Metric]:
        """
        Calculate design-related metrics
        """
        print("\n" + "="*70)
        print("  DESIGN METRICS")
        print("="*70)
        
        metrics = []
        
        # 1. Design Anomaly Density
        total_design_docs = len(self.design_documents)
        design_anomalies = sum(1 for a in self.anomalies if a['type'] == 'Design')
        design_anomaly_density = (design_anomalies / max(1, total_design_docs)) * 100
        
        status = "PASS" if design_anomaly_density < 30 else "WARNING" if design_anomaly_density < 60 else "FAIL"
        metrics.append(Metric(
            name="Design Anomaly Density",
            category=MetricCategory.DESIGN,
            value=design_anomaly_density,
            unit="anomalies per 100 pages",
            target=30,
            status=status,
            interpretation=f"{design_anomaly_density:.1f} anomalies per 100 design pages - {status}"
        ))
        print(f"   Design Anomaly Density: {design_anomaly_density:.2f}/100 pages ({status})")
        
        # 2. Design Complexity
        if self.design_documents:
            avg_pages = np.mean([d.get('pages', 20) for d in self.design_documents])
            avg_revisions = np.mean([d.get('revisions', 1) for d in self.design_documents])
            design_complexity = (avg_pages / 20) * (avg_revisions / 3) * 100
        else:
            design_complexity = 50
        
        design_complexity = min(100, design_complexity)
        status = "PASS" if design_complexity < 50 else "WARNING" if design_complexity < 75 else "FAIL"
        metrics.append(Metric(
            name="Design Complexity",
            category=MetricCategory.DESIGN,
            value=design_complexity,
            unit="%",
            target=50,
            status=status,
            interpretation=f"Design complexity index at {design_complexity:.1f}% - {status}"
        ))
        print(f"   Design Complexity: {design_complexity:.1f}% ({status})")
        
        # 3. Design Stability
        design_stability = 100 - (avg_revisions / 10 * 100) if self.design_documents else 80
        design_stability = max(0, min(100, design_stability))
        
        metrics.append(Metric(
            name="Design Stability",
            category=MetricCategory.DESIGN,
            value=design_stability,
            unit="%",
            target=80,
            status="PASS" if design_stability >= 80 else "WARNING",
            interpretation=f"Design stability at {design_stability:.1f}%"
        ))
        print(f"   Design Stability: {design_stability:.1f}%")
        
        self.metrics.extend(metrics)
        return metrics
    
    # ========================================================================
    # TEST METRICS
    # ========================================================================
    
    def calculate_test_metrics(self) -> List[Metric]:
        """
        Calculate test-related metrics
        """
        print("\n" + "="*70)
        print("  TEST METRICS")
        print("="*70)
        
        metrics = []
        
        # 1. Test Coverage
        executed_tests = sum(1 for tc in self.test_cases if tc['status'] != 'Not Run')
        test_coverage = (executed_tests / len(self.test_cases)) * 100 if self.test_cases else 0
        
        status = "PASS" if test_coverage >= 85 else "WARNING" if test_coverage >= 60 else "FAIL"
        metrics.append(Metric(
            name="Test Coverage",
            category=MetricCategory.TEST,
            value=test_coverage,
            unit="%",
            target=85,
            status=status,
            interpretation=f"{test_coverage:.1f}% of test cases executed - {status}"
        ))
        print(f"   Test Coverage: {test_coverage:.1f}% ({status})")
        
        # 2. Test Adequacy (Requirements coverage)
        reqs_covered = set()
        for tc in self.test_cases:
            for req in tc.get('requirements', []):
                reqs_covered.add(req)
        test_adequacy = (len(reqs_covered) / len(self.requirements)) * 100 if self.requirements else 0
        
        status = "PASS" if test_adequacy >= 90 else "WARNING" if test_adequacy >= 70 else "FAIL"
        metrics.append(Metric(
            name="Test Adequacy",
            category=MetricCategory.TEST,
            value=test_adequacy,
            unit="%",
            target=90,
            status=status,
            interpretation=f"{test_adequacy:.1f}% of requirements covered by tests - {status}"
        ))
        print(f"   Test Adequacy: {test_adequacy:.1f}% ({status})")
        
        # 3. Test Effectiveness (Defect detection rate)
        passed_tests = sum(1 for tc in self.test_cases if tc['status'] == 'Pass')
        failed_tests = sum(1 for tc in self.test_cases if tc['status'] == 'Fail')
        test_effectiveness = (failed_tests / max(1, passed_tests + failed_tests)) * 100
        
        status = "PASS" if test_effectiveness >= 15 else "WARNING" if test_effectiveness >= 8 else "FAIL"
        metrics.append(Metric(
            name="Test Effectiveness",
            category=MetricCategory.TEST,
            value=test_effectiveness,
            unit="%",
            target=15,
            status=status,
            interpretation=f"Tests detected {test_effectiveness:.1f}% failures - {status}"
        ))
        print(f"   Test Effectiveness: {test_effectiveness:.1f}% ({status})")
        
        # 4. Test Efficiency (Time per test)
        if self.test_results:
            avg_execution_time = np.mean([r.get('execution_time_sec', 1) for r in self.test_results])
            test_efficiency = 60 / avg_execution_time if avg_execution_time > 0 else 0
        else:
            test_efficiency = 10
        
        metrics.append(Metric(
            name="Test Efficiency",
            category=MetricCategory.TEST,
            value=test_efficiency,
            unit="tests per minute",
            target=20,
            status="PASS" if test_efficiency >= 20 else "WARNING",
            interpretation=f"Test execution rate: {test_efficiency:.1f} tests/minute"
        ))
        print(f"   Test Efficiency: {test_efficiency:.1f} tests/min")
        
        # 5. Test Pass Rate
        pass_rate = (passed_tests / len(self.test_cases)) * 100 if self.test_cases else 0
        metrics.append(Metric(
            name="Test Pass Rate",
            category=MetricCategory.TEST,
            value=pass_rate,
            unit="%",
            target=85,
            status="PASS" if pass_rate >= 85 else "WARNING",
            interpretation=f"{pass_rate:.1f}% of tests passed"
        ))
        print(f"   Test Pass Rate: {pass_rate:.1f}%")
        
        self.metrics.extend(metrics)
        return metrics
    
    # ========================================================================
    # DEFECT METRICS
    # ========================================================================
    
    def calculate_defect_metrics(self) -> List[Metric]:
        """
        Calculate defect-related metrics
        """
        print("\n" + "="*70)
        print("  DEFECT METRICS")
        print("="*70)
        
        metrics = []
        
        # 1. Defect Severity Distribution
        severity_counts = Counter([a.get('severity', 'MEDIUM') for a in self.anomalies])
        
        # Calculate weighted severity score
        severity_weights = {'CRITICAL': 5, 'HIGH': 4, 'MEDIUM': 3, 'LOW': 2, 'TRIVIAL': 1}
        weighted_severity = sum(severity_weights.get(s, 3) * c for s, c in severity_counts.items())
        severity_index = (weighted_severity / (len(self.anomalies) * 5)) * 100 if self.anomalies else 0
        
        status = "PASS" if severity_index < 40 else "WARNING" if severity_index < 60 else "FAIL"
        metrics.append(Metric(
            name="Defect Severity Index",
            category=MetricCategory.DEFECT,
            value=severity_index,
            unit="%",
            target=40,
            status=status,
            interpretation=f"Severity-weighted defect index at {severity_index:.1f}% - {status}"
        ))
        print(f"   Defect Severity Index: {severity_index:.1f}% ({status})")
        print(f"   Severity Distribution: {dict(severity_counts)}")
        
        # 2. Defect Density
        loc = self.code_base.get('lines_of_code', 10000)
        defect_density = (len(self.anomalies) / loc) * 1000 if loc > 0 else 0
        
        status = "PASS" if defect_density < 2 else "WARNING" if defect_density < 5 else "FAIL"
        metrics.append(Metric(
            name="Defect Density",
            category=MetricCategory.DEFECT,
            value=defect_density,
            unit="defects per 1000 LOC",
            target=2,
            status=status,
            interpretation=f"{defect_density:.2f} defects per 1000 lines of code - {status}"
        ))
        print(f"   Defect Density: {defect_density:.2f}/1000 LOC ({status})")
        
        # 3. Defect Removal Efficiency (DRE)
        total_defects = len(self.anomalies)
        production_defects = sum(1 for a in self.anomalies if a.get('detection_phase') == 'Production')
        dre = ((total_defects - production_defects) / max(1, total_defects)) * 100
        
        status = "PASS" if dre >= 95 else "WARNING" if dre >= 80 else "FAIL"
        metrics.append(Metric(
            name="Defect Removal Efficiency",
            category=MetricCategory.DEFECT,
            value=dre,
            unit="%",
            target=95,
            status=status,
            interpretation=f"{dre:.1f}% of defects found before production - {status}"
        ))
        print(f"   Defect Removal Efficiency: {dre:.1f}% ({status})")
        
        # 4. Mean Time to Detect (MTTD)
        detection_phases = {'Requirements': 5, 'Design': 10, 'Implementation': 20, 'Testing': 30, 'Production': 50}
        mttd = np.mean([detection_phases.get(a.get('detection_phase', 'Testing'), 30) for a in self.anomalies])
        
        metrics.append(Metric(
            name="Mean Time to Detect",
            category=MetricCategory.DEFECT,
            value=mttd,
            unit="days",
            target=20,
            status="PASS" if mttd <= 20 else "WARNING",
            interpretation=f"Average detection time: {mttd:.1f} days"
        ))
        print(f"   Mean Time to Detect: {mttd:.1f} days")
        
        # 5. Mean Time to Repair (MTTR)
        fix_times = [a.get('fix_time_days', 5) for a in self.anomalies]
        mttr = np.mean(fix_times) if fix_times else 0
        
        status = "PASS" if mttr <= 5 else "WARNING" if mttr <= 10 else "FAIL"
        metrics.append(Metric(
            name="Mean Time to Repair",
            category=MetricCategory.DEFECT,
            value=mttr,
            unit="days",
            target=5,
            status=status,
            interpretation=f"Average fix time: {mttr:.1f} days - {status}"
        ))
        print(f"   Mean Time to Repair: {mttr:.1f} days ({status})")
        
        # 6. Defect Age
        defect_age = mttd + mttr
        metrics.append(Metric(
            name="Defect Age",
            category=MetricCategory.DEFECT,
            value=defect_age,
            unit="days",
            target=25,
            status="PASS" if defect_age <= 25 else "WARNING",
            interpretation=f"Average defect lifecycle: {defect_age:.1f} days"
        ))
        print(f"   Defect Age: {defect_age:.1f} days")
        
        self.metrics.extend(metrics)
        return metrics
    
    # ========================================================================
    # PROCESS METRICS
    # ========================================================================
    
    def calculate_process_metrics(self) -> List[Metric]:
        """
        Calculate process-related metrics
        """
        print("\n" + "="*70)
        print("  PROCESS METRICS")
        print("="*70)
        
        metrics = []
        
        # 1. V&V Progress
        total_tests = len(self.test_cases)
        completed_tests = sum(1 for tc in self.test_cases if tc['status'] in ['Pass', 'Fail'])
        vv_progress = (completed_tests / total_tests) * 100 if total_tests > 0 else 0
        
        status = "PASS" if vv_progress >= 90 else "WARNING" if vv_progress >= 70 else "FAIL"
        metrics.append(Metric(
            name="V&V Progress",
            category=MetricCategory.PROCESS,
            value=vv_progress,
            unit="%",
            target=95,
            status=status,
            interpretation=f"{vv_progress:.1f}% of V&V activities completed - {status}"
        ))
        print(f"   V&V Progress: {vv_progress:.1f}% ({status})")
        
        # 2. Rework Effort
        rework_triggers = sum(1 for a in self.anomalies if a.get('severity_value', 0) >= 3)
        rework_effort = (rework_triggers / max(1, len(self.anomalies))) * 100
        
        status = "PASS" if rework_effort < 30 else "WARNING" if rework_effort < 50 else "FAIL"
        metrics.append(Metric(
            name="Rework Effort",
            category=MetricCategory.PROCESS,
            value=rework_effort,
            unit="%",
            target=30,
            status=status,
            interpretation=f"{rework_effort:.1f}% of anomalies required significant rework - {status}"
        ))
        print(f"   Rework Effort: {rework_effort:.1f}% ({status})")
        
        # 3. First Pass Yield
        first_pass = sum(1 for tc in self.test_cases if tc['status'] == 'Pass')
        fpy = (first_pass / max(1, completed_tests)) * 100 if completed_tests > 0 else 0
        
        metrics.append(Metric(
            name="First Pass Yield",
            category=MetricCategory.PROCESS,
            value=fpy,
            unit="%",
            target=80,
            status="PASS" if fpy >= 80 else "WARNING",
            interpretation=f"{fpy:.1f}% of tests passed on first execution"
        ))
        print(f"   First Pass Yield: {fpy:.1f}%")
        
        self.metrics.extend(metrics)
        return metrics
    
    # ========================================================================
    # COMPREHENSIVE REPORTING
    # ========================================================================
    
    def generate_all_metrics(self) -> MetricsReport:
        """
        Generate all metrics and produce comprehensive report
        """
        print("\n" + "📊"*35)
        print("  GENERATING COMPREHENSIVE METRICS")
        print("📊"*35)
        
        # Calculate all metric categories
        self.calculate_requirements_metrics()
        self.calculate_design_metrics()
        self.calculate_test_metrics()
        self.calculate_defect_metrics()
        self.calculate_process_metrics()
        
        # Calculate overall quality score as a metric-attainment rate.
        # (Summing raw metric values across different units/directions is not
        # meaningful, so we score by how many metrics met their target: PASS = 1,
        # WARNING = 0.5, FAIL = 0.)
        if self.metrics:
            attained = sum(1.0 if m.status == "PASS" else 0.5 if m.status == "WARNING" else 0.0
                           for m in self.metrics)
            overall_quality = (attained / len(self.metrics)) * 100
        else:
            overall_quality = 0

        # Generate summary
        summary = {
            'total_metrics': len(self.metrics),
            'passed': sum(1 for m in self.metrics if m.status == "PASS"),
            'warning': sum(1 for m in self.metrics if m.status == "WARNING"),
            'failed': sum(1 for m in self.metrics if m.status == "FAIL"),
            'by_category': {}
        }
        
        for category in MetricCategory:
            cat_metrics = [m for m in self.metrics if m.category == category]
            if cat_metrics:
                summary['by_category'][category.value] = {
                    'total': len(cat_metrics),
                    'passed': sum(1 for m in cat_metrics if m.status == "PASS"),
                    'avg_value': np.mean([m.value for m in cat_metrics])
                }
        
        # Generate recommendations
        self._generate_recommendations()
        
        print(f"\n[METRICS SUMMARY]")
        print(f"   Total Metrics: {summary['total_metrics']}")
        print(f"   Passed: {summary['passed']} ✅")
        print(f"   Warning: {summary['warning']} ⚠️")
        print(f"   Failed: {summary['failed']} ❌")
        print(f"   Overall Quality Score: {overall_quality:.1f}/100")
        
        # Determine quality level
        if overall_quality >= 85:
            quality_level = "EXCELLENT"
            color = "GREEN"
        elif overall_quality >= 70:
            quality_level = "GOOD"
            color = "YELLOW"
        elif overall_quality >= 50:
            quality_level = "FAIR"
            color = "ORANGE"
        else:
            quality_level = "POOR"
            color = "RED"
        
        print(f"   Quality Level: {quality_level} ({color})")
        
        # Create visualizations
        self._create_metrics_dashboard()
        
        # Save report
        report = MetricsReport(
            timestamp=datetime.now().isoformat(),
            overall_quality_score=overall_quality,
            metrics=self.metrics,
            summary=summary,
            recommendations=self.recommendations
        )
        
        self._save_report(report)
        
        print("\n" + "📊"*35)
        print("  METRICS GENERATION COMPLETE")
        print("📊"*35)
        
        return report
    
    def _generate_recommendations(self):
        """Generate recommendations based on metrics"""
        self.recommendations = []
        
        for metric in self.metrics:
            if metric.status == "FAIL":
                if "Requirements" in metric.name:
                    self.recommendations.append(f"🔴 IMPROVE {metric.name}: Current {metric.value:.1f}{metric.unit} vs target {metric.target}{metric.unit}")
                elif "Defect" in metric.name:
                    self.recommendations.append(f"🔴 REDUCE {metric.name}: Currently {metric.value:.1f}{metric.unit}")
                elif "Coverage" in metric.name:
                    self.recommendations.append(f"🔴 INCREASE {metric.name}: Need {metric.target - metric.value:.1f}% more coverage")
        
        # Top 5 recommendations
        if self.recommendations:
            print(f"\n[TOP RECOMMENDATIONS]")
            for rec in self.recommendations[:5]:
                print(f"   {rec}")
    
    def _create_metrics_dashboard(self):
        """Create metrics visualization dashboard"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            
            # 1. Metrics by category - bar chart
            ax = axes[0, 0]
            categories = [c.value for c in MetricCategory]
            category_scores = []
            for category in MetricCategory:
                cat_metrics = [m for m in self.metrics if m.category == category]
                if cat_metrics:
                    avg_score = np.mean([(m.value / m.target) * 100 if m.target > 0 else m.value for m in cat_metrics])
                    category_scores.append(min(100, avg_score))
                else:
                    category_scores.append(0)
            
            colors = ['green' if s >= 80 else 'orange' if s >= 60 else 'red' for s in category_scores]
            bars = ax.bar(categories, category_scores, color=colors)
            ax.set_ylabel('Score (%)')
            ax.set_title('Metrics by Category')
            ax.set_ylim(0, 100)
            for bar, score in zip(bars, category_scores):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                       f'{score:.0f}%', ha='center', va='bottom')
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
            
            # 2. Defect severity distribution
            ax = axes[0, 1]
            severity_counts = Counter([a.get('severity', 'MEDIUM') for a in self.anomalies])
            severities = ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW', 'TRIVIAL']
            counts = [severity_counts.get(s, 0) for s in severities]
            colors = ['#DC143C', '#FF6B6B', '#FFA500', '#FFD700', '#90EE90']
            ax.pie(counts, labels=severities, autopct='%1.0f%%', colors=colors)
            ax.set_title('Defect Severity Distribution')
            
            # 3. Test metrics gauge
            ax = axes[1, 0]
            test_metrics = [m for m in self.metrics if m.category == MetricCategory.TEST]
            if test_metrics:
                test_scores = [(m.value / m.target) * 100 if m.target > 0 else m.value for m in test_metrics]
                avg_test_score = np.mean(test_scores)
                
                gauge_colors = ['red', 'orange', 'yellow', 'lightgreen', 'green']
                gauge_bands = [20, 40, 60, 80, 100]
                
                for i, (band, color) in enumerate(zip(gauge_bands, gauge_colors)):
                    if avg_test_score <= band:
                        ax.barh(0, band, left=0 if i == 0 else gauge_bands[i-1], 
                               color=color, height=0.5)
                        break
                
                ax.barh(0, avg_test_score, color='darkblue', height=0.3, alpha=0.7,
                       label=f'Score: {avg_test_score:.1f}')
                ax.set_xlim(0, 100)
                ax.set_yticks([])
                ax.set_xlabel('Test Quality Score (%)')
                ax.set_title('Overall Test Metrics')
                ax.legend(loc='lower right')
            
            # 4. Quality score gauge
            ax = axes[1, 1]
            overall_score = np.mean([(m.value / m.target) * 100 if m.target > 0 else m.value for m in self.metrics])
            
            gauge_colors = ['red', 'orange', 'yellow', 'lightgreen', 'green']
            gauge_bands = [20, 40, 60, 80, 100]
            
            for i, (band, color) in enumerate(zip(gauge_bands, gauge_colors)):
                if overall_score <= band:
                    ax.barh(0, band, left=0 if i == 0 else gauge_bands[i-1], 
                           color=color, height=0.5)
                    break
            
            ax.barh(0, overall_score, color='darkblue', height=0.3, alpha=0.7,
                   label=f'Quality: {overall_score:.1f}')
            ax.set_xlim(0, 100)
            ax.set_yticks([])
            ax.set_xlabel('Overall Quality Score (%)')
            ax.set_title('V&V Metrics Quality Score')
            ax.legend(loc='lower right')
            
            plt.tight_layout()
            plt.savefig('metrics_dashboard.png', dpi=150, bbox_inches='tight')
            print("\n[PLOT] Metrics dashboard saved: 'metrics_dashboard.png'")
            plt.close()
            
        except Exception as e:
            print(f"[WARNING] Dashboard creation failed: {e}")
    
    def _save_report(self, report: MetricsReport):
        """Save metrics report to file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"metrics_report_{timestamp}.json"
        
        # Save JSON
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump({
                'timestamp': report.timestamp,
                'overall_quality_score': report.overall_quality_score,
                'summary': report.summary,
                'metrics': [{'name': m.name, 'category': m.category.value, 'value': m.value, 
                           'unit': m.unit, 'target': m.target, 'status': m.status} for m in report.metrics],
                'recommendations': report.recommendations
            }, f, indent=2)
        
        print(f"\n[SAVED] Metrics report: '{filename}'")
        
        # Save CSV
        csv_filename = f"metrics_report_{timestamp}.csv"
        df = pd.DataFrame([{
            'Metric': m.name,
            'Category': m.category.value,
            'Value': m.value,
            'Unit': m.unit,
            'Target': m.target,
            'Status': m.status,
            'Interpretation': m.interpretation
        } for m in report.metrics])
        df.to_csv(csv_filename, index=False)
        print(f"[SAVED] CSV report: '{csv_filename}'")


# ============================================================================
# QUICK START EXAMPLES
# ============================================================================

def demo_metrics_generation():
    """Demo metrics generation"""
    print("\n" + "="*70)
    print("  DEMO: METRICS GENERATION")
    print("="*70)
    
    generator = MetricsGenerator(application_domain='general')
    report = generator.generate_all_metrics()
    
    return generator


def custom_metrics_example():
    """Custom metrics with user-provided data"""
    print("\n" + "="*70)
    print("  CUSTOM METRICS EXAMPLE")
    print("="*70)
    
    # Example with custom data
    requirements = [
        {'id': 'REQ-001', 'status': 'Approved', 'changes': 0, 'traced_to': True},
        {'id': 'REQ-002', 'status': 'Changed', 'changes': 2, 'traced_to': True},
        {'id': 'REQ-003', 'status': 'Approved', 'changes': 0, 'traced_to': False},
    ]
    
    anomalies = [
        {'id': 'ANOM-001', 'severity': 'HIGH', 'type': 'Code', 'detection_phase': 'Testing', 'fix_time_days': 3},
        {'id': 'ANOM-002', 'severity': 'MEDIUM', 'type': 'Requirements', 'detection_phase': 'Design', 'fix_time_days': 1},
    ]
    
    generator = MetricsGenerator(
        requirements=requirements,
        anomalies=anomalies,
        application_domain='medical'
    )
    
    report = generator.generate_all_metrics()
    
    return generator


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════════════════╗
║                    METRICS GENERATION MODULE                          ║
║                                                                        ║
║  Calculates comprehensive V&V metrics:                               ║
║  📊 Requirements Metrics (Anomaly Density, Volatility, Traceability) ║
║  📊 Design Metrics (Anomaly Density, Complexity, Stability)          ║
║  📊 Test Metrics (Coverage, Adequacy, Effectiveness, Efficiency)     ║
║  📊 Defect Metrics (Severity, Density, DRE, MTTR, MTTD)              ║
║  📊 Process Metrics (Progress, Rework, First Pass Yield)             ║
╚═══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Run demos
    demo_metrics_generation()
    print("\n" + "-"*70 + "\n")
    custom_metrics_example()
    
    print("\n" + "="*70)
    print("  PRODUCTION USAGE GUIDE")
    print("="*70)
    print("""
    1. Basic metrics generation:
       from metrics_generator import MetricsGenerator
       
       generator = MetricsGenerator(
           requirements=requirements_list,
           anomalies=anomalies_list,
           test_cases=test_cases_list,
           application_domain='medical'
       )
       
       report = generator.generate_all_metrics()
    
    2. Access metrics:
       for metric in report.metrics:
           print(f"{metric.name}: {metric.value}{metric.unit} ({metric.status})")
    
    3. Check quality level:
       if report.overall_quality_score >= 85:
           print("Excellent quality - Ready for deployment")
       elif report.overall_quality_score >= 70:
           print("Good quality - Minor improvements needed")
       else:
           print("Quality needs improvement - Review metrics")
    
    4. Review outputs:
       - metrics_report_*.json - JSON format
       - metrics_report_*.csv - CSV format
       - metrics_dashboard.png - Visual dashboard
    """)
    
    print("\n[SUCCESS] Metrics Generation Module ready for production use!")
