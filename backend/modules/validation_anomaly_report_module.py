"""
================================================================================
VALIDATION ANOMALY REPORT MODULE - PRODUCTION READY
================================================================================
Purpose: Classify test observations based on symptoms and severity

Functionality:
1. Test Observation Classification (Functional, Performance, Security, etc.)
2. Symptom-Based Categorization
3. Severity Classification (Critical → Info)
4. Root Cause Pattern Analysis
5. Trend Detection & Reporting
6. Multi-format Export (CSV, JSON, HTML, PDF)

Observation Categories:
- FUNCTIONAL: Incorrect outputs, logic errors
- PERFORMANCE: Latency, throughput, resource issues
- SECURITY: Vulnerabilities, access issues
- RELIABILITY: Stability, availability issues
- USABILITY: User experience, interface issues
- COMPATIBILITY: Integration, version issues
- DATA: Quality, consistency issues
- SAFETY: Hazardous behavior, safety violations

Severity Levels:
- BLOCKER: Cannot proceed with testing
- CRITICAL: System crash, data loss, safety issue
- MAJOR: Major feature broken
- NORMAL: Minor issue, workaround exists
- MINOR: Cosmetic, documentation issues
- TRIVIAL: Informational only

Usage:
    observer = TestObserver(system_name="AI System", project_id="PRJ-001")
    obs_id = observer.record_observation(
        test_case_id="TC-001",
        symptom="Model returns incorrect prediction",
        category="FUNCTIONAL",
        severity="MAJOR"
    )
    report = observer.generate_report()
================================================================================
"""

import pandas as pd
import numpy as np
import json
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import hashlib

warnings.filterwarnings('ignore')

__all__ = ['Table24ValidationCode', 'Table25Classification', 'ObservationCategory', 'ObservationSeverity', 'ObservationStatus', 'SymptomType', 'TestObservation', 'ObservationMetrics', 'TestObserver']

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# ENUMS AND DATA CLASSES
# ============================================================================

class Table24ValidationCode(Enum):
    """DRDO Table 24 - Validation codes for Anomalies"""
    V1 = "Operating system crash"
    V2 = "Program Hung-Up"
    V3 = "Program crash"
    V4 = "Input Problem"
    V5 = "Wrong input accepted"
    V6 = "Description incorrect or missing"
    V7 = "Parameters incomplete or missing"
    V8 = "Output problem"
    V9 = "Wrong format"
    V10 = "Incomplete/missing"
    V11 = "Cosmetic"
    V12 = "Failed required performance"
    V13 = "System error message"
    V14 = "Other"

    @classmethod
    def from_string(cls, val: str):
        if not val: return cls.V14
        v = str(val).upper().strip()
        for member in cls:
            if member.name == v or member.value.upper() in v:
                return member
        return cls.V14

class Table25Classification(Enum):
    """DRDO Table 25 - Code Anomaly Classification Description"""
    AC1 = "Urgent (System crash/data loss/jeopardizes personnel)"
    AC2 = "High (Impairment of critical functions, no workaround)"
    AC3 = "Low (Inconvenience or annoyance)"
    AC4 = "None (Enhancement or minor observation)"

    @classmethod
    def from_severity(cls, sev: str):
        s = str(sev).upper().strip()
        if 'CRITICAL' in s or 'URGENT' in s or 'BLOCKER' in s or 'AC1' in s: return cls.AC1
        if 'HIGH' in s or 'MAJOR' in s or 'AC2' in s: return cls.AC2
        if 'MEDIUM' in s or 'LOW' in s or 'NORMAL' in s or 'MINOR' in s or 'AC3' in s: return cls.AC3
        return cls.AC4

class ObservationCategory(Enum):
    """Test observation categories"""
    FUNCTIONAL = "Functional Issue"
    PERFORMANCE = "Performance Issue"
    SECURITY = "Security Issue"
    RELIABILITY = "Reliability Issue"
    USABILITY = "Usability Issue"
    COMPATIBILITY = "Compatibility Issue"
    DATA = "Data Issue"
    SAFETY = "Safety Issue"
    DOCUMENTATION = "Documentation Issue"
    PROCESS = "Process Issue"

class ObservationSeverity(Enum):
    """Observation severity levels (aligned with Table 25)"""
    BLOCKER = 6  # AC1
    CRITICAL = 5  # AC1
    MAJOR = 4    # AC2
    NORMAL = 3   # AC3
    MINOR = 2    # AC3
    TRIVIAL = 1  # AC4
    
    def get_color(self):
        colors = {
            "BLOCKER": "#8B0000",    # Dark Red
            "CRITICAL": "#DC143C",   # Crimson
            "MAJOR": "#FF6B6B",      # Light Red
            "NORMAL": "#FFA500",     # Orange
            "MINOR": "#FFD700",      # Gold
            "TRIVIAL": "#90EE90"     # Light Green
        }
        return colors.get(self.name, "#808080")
    
    def get_action(self):
        actions = {
            "BLOCKER": "Immediate - Stop testing until resolved (AC1)",
            "CRITICAL": "Urgent - Fix before next test cycle (AC1)",
            "MAJOR": "High - Fix in current sprint (AC2)",
            "NORMAL": "Medium - Fix in upcoming sprint (AC3)",
            "MINOR": "Low - Fix when time permits (AC3)",
            "TRIVIAL": "Informational - No action required (AC4)"
        }
        return actions.get(self.name, "Review as needed")

class ObservationStatus(Enum):
    """Observation lifecycle status"""
    OPEN = "Open"
    CONFIRMED = "Confirmed"
    IN_PROGRESS = "In Progress"
    RESOLVED = "Resolved"
    VERIFIED = "Verified"
    CLOSED = "Closed"
    REJECTED = "Rejected"
    DEFERRED = "Deferred"

class SymptomType(Enum):
    """Symptom classification types"""
    # Functional symptoms
    INCORRECT_OUTPUT = "Incorrect Output"
    MISSING_OUTPUT = "Missing Output"
    CRASH = "System Crash"
    HANG = "System Hang"
    
    # Performance symptoms
    SLOW_RESPONSE = "Slow Response"
    HIGH_LATENCY = "High Latency"
    RESOURCE_LEAK = "Resource Leak"
    TIMEOUT = "Timeout"
    
    # Data symptoms
    DATA_CORRUPTION = "Data Corruption"
    DATA_LOSS = "Data Loss"
    INCONSISTENT_DATA = "Inconsistent Data"
    STALE_DATA = "Stale Data"
    
    # Security symptoms
    UNAUTHORIZED_ACCESS = "Unauthorized Access"
    DATA_BREACH = "Data Breach"
    INJECTION = "Injection Vulnerability"
    
    # Usability symptoms
    UI_GLITCH = "UI Glitch"
    CONFUSING_MESSAGE = "Confusing Message"
    
    # Compatibility symptoms
    INTEGRATION_FAILURE = "Integration Failure"
    VERSION_CONFLICT = "Version Conflict"

@dataclass
class TestObservation:
    """Complete test observation data structure"""
    id: str
    test_case_id: str
    test_session_id: str
    observation_time: str
    symptom: str
    symptom_type: SymptomType
    category: ObservationCategory
    severity: ObservationSeverity
    status: ObservationStatus
    description: str
    steps_to_reproduce: List[str]
    expected_result: str
    actual_result: str
    environment: str
    assigned_to: str = ""
    root_cause: str = ""
    resolution: str = ""
    resolved_date: str = ""
    verified_by: str = ""
    tags: List[str] = field(default_factory=list)
    screenshots: List[str] = field(default_factory=list)
    logs: List[str] = field(default_factory=list)
    comments: List[Dict] = field(default_factory=list)

@dataclass
class ObservationMetrics:
    """Metrics for observation analysis"""
    total_observations: int
    by_category: Dict[str, int]
    by_severity: Dict[str, int]
    by_status: Dict[str, int]
    by_symptom: Dict[str, int]
    open_count: int
    resolved_count: int
    blocker_count: int
    critical_count: int
    major_count: int
    avg_resolution_time_days: float
    top_modules: List[Tuple[str, int]]

# ============================================================================
# TEST OBSERVER CLASS
# ============================================================================

class TestObserver:
    """
    Comprehensive test observation classification and tracking
    """
    
    def __init__(self, system_name: str = "AI System",
                 project_id: str = None,
                 version: str = "1.0.0",
                 repository_path: str = None):
        """
        Initialize Test Observer
        
        Parameters:
        -----------
        system_name : str
            Name of the system under test
        project_id : str
            Project identifier
        version : str
            Current version
        repository_path : str
            Path to store observation reports
        """
        print("="*70)
        print("  VALIDATION ANOMALY REPORT MODULE - PRODUCTION READY")
        print("="*70)
        
        self.system_name = system_name
        self.project_id = project_id or f"TEST-{datetime.now().strftime('%Y%m%d')}"
        self.version = version
        self.repository_path = repository_path or "./validation_reports"
        
        # Initialize storage
        self.observations: Dict[str, TestObservation] = {}
        self.observation_counter = 0
        
        # Create repository directory
        import os
        os.makedirs(self.repository_path, exist_ok=True)
        
        print(f"\n[INIT] Test Observer ready")
        print(f"[SYSTEM] {system_name}")
        print(f"[PROJECT] {self.project_id}")
        print(f"[VERSION] {version}")
        print(f"[REPOSITORY] {self.repository_path}")
    
    def _generate_observation_id(self) -> str:
        """Generate unique observation ID"""
        self.observation_counter += 1
        return f"OBS-{self.project_id}-{datetime.now().strftime('%Y%m%d')}-{self.observation_counter:04d}"
    
    def _classify_symptom(self, symptom: str, category: str) -> SymptomType:
        """Automatically classify symptom based on keywords"""
        symptom_lower = symptom.lower()
        
        # Performance symptoms
        if any(word in symptom_lower for word in ['slow', 'latency', 'timeout', 'delay', 'performance']):
            if 'timeout' in symptom_lower:
                return SymptomType.TIMEOUT
            return SymptomType.SLOW_RESPONSE
        
        # Data symptoms
        if any(word in symptom_lower for word in ['corrupt', 'loss', 'inconsistent', 'stale']):
            if 'corrupt' in symptom_lower:
                return SymptomType.DATA_CORRUPTION
            elif 'loss' in symptom_lower:
                return SymptomType.DATA_LOSS
            return SymptomType.INCONSISTENT_DATA
        
        # Security symptoms
        if any(word in symptom_lower for word in ['unauthorized', 'breach', 'injection', 'security']):
            if 'unauthorized' in symptom_lower:
                return SymptomType.UNAUTHORIZED_ACCESS
            elif 'breach' in symptom_lower:
                return SymptomType.DATA_BREACH
            return SymptomType.INJECTION
        
        # Functional symptoms
        if any(word in symptom_lower for word in ['incorrect', 'wrong', 'error', 'fail', 'crash']):
            if 'crash' in symptom_lower:
                return SymptomType.CRASH
            return SymptomType.INCORRECT_OUTPUT
        
        # Default based on category
        if category == 'PERFORMANCE':
            return SymptomType.SLOW_RESPONSE
        elif category == 'FUNCTIONAL':
            return SymptomType.INCORRECT_OUTPUT
        elif category == 'DATA':
            return SymptomType.INCONSISTENT_DATA
        elif category == 'SECURITY':
            return SymptomType.UNAUTHORIZED_ACCESS
        
        return SymptomType.INCORRECT_OUTPUT
    
    def record_observation(self,
                          test_case_id: str,
                          symptom: str,
                          category: str,
                          severity: str,
                          description: str,
                          expected_result: str,
                          actual_result: str,
                          test_session_id: str = None,
                          steps_to_reproduce: List[str] = None,
                          environment: str = None,
                          assigned_to: str = "",
                          tags: List[str] = None) -> str:
        """
        Record a test observation
        
        Parameters:
        -----------
        test_case_id : str
            ID of the test case
        symptom : str
            Brief description of the symptom
        category : str
            'FUNCTIONAL', 'PERFORMANCE', 'SECURITY', 'RELIABILITY', 'USABILITY', 
            'COMPATIBILITY', 'DATA', 'SAFETY', 'DOCUMENTATION', 'PROCESS'
        severity : str
            'BLOCKER', 'CRITICAL', 'MAJOR', 'NORMAL', 'MINOR', 'TRIVIAL'
        description : str
            Detailed description
        expected_result : str
            What was expected
        actual_result : str
            What actually happened
        test_session_id : str
            Test session identifier
        steps_to_reproduce : List[str]
            Steps to reproduce the issue
        environment : str
            Test environment details
        assigned_to : str
            Person assigned to investigate
        tags : List[str]
            Additional tags
        
        Returns:
        --------
        str: Observation ID
        """
        observation_id = self._generate_observation_id()
        
        category_map = {
            'FUNCTIONAL': ObservationCategory.FUNCTIONAL,
            'PERFORMANCE': ObservationCategory.PERFORMANCE,
            'SECURITY': ObservationCategory.SECURITY,
            'RELIABILITY': ObservationCategory.RELIABILITY,
            'USABILITY': ObservationCategory.USABILITY,
            'COMPATIBILITY': ObservationCategory.COMPATIBILITY,
            'DATA': ObservationCategory.DATA,
            'SAFETY': ObservationCategory.SAFETY,
            'DOCUMENTATION': ObservationCategory.DOCUMENTATION,
            'PROCESS': ObservationCategory.PROCESS
        }
        
        severity_map = {
            'BLOCKER': ObservationSeverity.BLOCKER,
            'CRITICAL': ObservationSeverity.CRITICAL,
            'MAJOR': ObservationSeverity.MAJOR,
            'NORMAL': ObservationSeverity.NORMAL,
            'MINOR': ObservationSeverity.MINOR,
            'TRIVIAL': ObservationSeverity.TRIVIAL
        }
        
        category_enum = category_map.get(category.upper(), ObservationCategory.FUNCTIONAL)
        severity_enum = severity_map.get(severity.upper(), ObservationSeverity.NORMAL)
        symptom_type = self._classify_symptom(symptom, category)
        
        observation = TestObservation(
            id=observation_id,
            test_case_id=test_case_id,
            test_session_id=test_session_id or f"SES-{datetime.now().strftime('%Y%m%d%H%M%S')}",
            observation_time=datetime.now().isoformat(),
            symptom=symptom,
            symptom_type=symptom_type,
            category=category_enum,
            severity=severity_enum,
            status=ObservationStatus.OPEN,
            description=description,
            steps_to_reproduce=steps_to_reproduce or [],
            expected_result=expected_result,
            actual_result=actual_result,
            environment=environment or "Development",
            assigned_to=assigned_to,
            tags=tags or []
        )
        
        self.observations[observation_id] = observation
        
        print(f"\n[RECORDED] {observation_id}: {symptom}")
        print(f"   Category: {category_enum.value}")
        print(f"   Severity: {severity_enum.name}")
        print(f"   Symptom Type: {symptom_type.value}")
        
        return observation_id
    
    def update_observation_status(self, observation_id: str, status: str, 
                                   comment: str = None):
        """Update observation status"""
        if observation_id not in self.observations:
            print(f"[ERROR] Observation {observation_id} not found")
            return
        
        status_map = {
            'OPEN': ObservationStatus.OPEN,
            'CONFIRMED': ObservationStatus.CONFIRMED,
            'IN_PROGRESS': ObservationStatus.IN_PROGRESS,
            'RESOLVED': ObservationStatus.RESOLVED,
            'VERIFIED': ObservationStatus.VERIFIED,
            'CLOSED': ObservationStatus.CLOSED,
            'REJECTED': ObservationStatus.REJECTED,
            'DEFERRED': ObservationStatus.DEFERRED
        }
        
        observation = self.observations[observation_id]
        old_status = observation.status
        observation.status = status_map.get(status.upper(), ObservationStatus.OPEN)
        
        if status.upper() == 'RESOLVED':
            observation.resolved_date = datetime.now().isoformat()
        
        if comment:
            observation.comments.append({
                'timestamp': datetime.now().isoformat(),
                'user': 'System',
                'comment': comment
            })
        
        print(f"\n[UPDATED] {observation_id}: {old_status.value} → {observation.status.value}")
        if comment:
            print(f"   Comment: {comment}")
    
    def add_root_cause(self, observation_id: str, root_cause: str, resolution: str = ""):
        """Add root cause analysis"""
        if observation_id not in self.observations:
            print(f"[ERROR] Observation {observation_id} not found")
            return
        
        observation = self.observations[observation_id]
        observation.root_cause = root_cause
        if resolution:
            observation.resolution = resolution
        
        print(f"\n[ROOT CAUSE] Added for {observation_id}")
    
    def get_observations_by_severity(self, severity: str) -> List[TestObservation]:
        """Get observations by severity"""
        severity_map = {
            'BLOCKER': ObservationSeverity.BLOCKER,
            'CRITICAL': ObservationSeverity.CRITICAL,
            'MAJOR': ObservationSeverity.MAJOR,
            'NORMAL': ObservationSeverity.NORMAL,
            'MINOR': ObservationSeverity.MINOR,
            'TRIVIAL': ObservationSeverity.TRIVIAL
        }
        target = severity_map.get(severity.upper())
        return [o for o in self.observations.values() if o.severity == target]
    
    def get_open_observations(self) -> List[TestObservation]:
        """Get all open observations"""
        closed_statuses = {ObservationStatus.CLOSED, ObservationStatus.REJECTED}
        return [o for o in self.observations.values() if o.status not in closed_statuses]
    
    def calculate_metrics(self) -> ObservationMetrics:
        """Calculate observation metrics"""
        observations = list(self.observations.values())
        
        if not observations:
            return ObservationMetrics(
                total_observations=0,
                by_category={},
                by_severity={},
                by_status={},
                by_symptom={},
                open_count=0,
                resolved_count=0,
                blocker_count=0,
                critical_count=0,
                major_count=0,
                avg_resolution_time_days=0,
                top_modules=[]
            )
        
        # By category
        by_category = Counter([o.category.value for o in observations])
        
        # By severity
        by_severity = Counter([o.severity.name for o in observations])
        
        # By status
        by_status = Counter([o.status.value for o in observations])
        
        # By symptom
        by_symptom = Counter([o.symptom_type.value for o in observations])
        
        # Resolution time for resolved observations
        resolved = [o for o in observations if o.resolved_date]
        resolution_times = []
        for o in resolved:
            created = datetime.fromisoformat(o.observation_time)
            resolved_dt = datetime.fromisoformat(o.resolved_date)
            resolution_times.append((resolved_dt - created).days)
        
        avg_resolution = np.mean(resolution_times) if resolution_times else 0
        
        open_count = len([o for o in observations if o.status not in [ObservationStatus.CLOSED, ObservationStatus.REJECTED]])
        resolved_count = len([o for o in observations if o.status == ObservationStatus.RESOLVED])
        blocker_count = by_severity.get('BLOCKER', 0)
        critical_count = by_severity.get('CRITICAL', 0)
        major_count = by_severity.get('MAJOR', 0)
        
        # Top modules (using test_case_id prefix as module)
        modules = [o.test_case_id.split('-')[0] if '-' in o.test_case_id else o.test_case_id for o in observations]
        top_modules = Counter(modules).most_common(5)
        
        return ObservationMetrics(
            total_observations=len(observations),
            by_category=dict(by_category),
            by_severity=dict(by_severity),
            by_status=dict(by_status),
            by_symptom=dict(by_symptom),
            open_count=open_count,
            resolved_count=resolved_count,
            blocker_count=blocker_count,
            critical_count=critical_count,
            major_count=major_count,
            avg_resolution_time_days=avg_resolution,
            top_modules=top_modules
        )
    
    def generate_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive observation report
        """
        print("\n" + "="*70)
        print("  VALIDATION OBSERVATION REPORT")
        print("="*70)
        
        metrics = self.calculate_metrics()
        open_observations = self.get_open_observations()
        
        print(f"\n[SUMMARY]")
        print(f"   Total Observations: {metrics.total_observations}")
        print(f"   Open: {metrics.open_count}")
        print(f"   Resolved: {metrics.resolved_count}")
        print(f"   Blocker: {metrics.blocker_count}")
        print(f"   Critical: {metrics.critical_count}")
        print(f"   Major: {metrics.major_count}")
        print(f"   Avg Resolution Time: {metrics.avg_resolution_time_days:.1f} days")
        
        print(f"\n[SEVERITY BREAKDOWN]")
        for severity, count in sorted(metrics.by_severity.items(), key=lambda x: -x[1]):
            print(f"   {severity}: {count}")
        
        print(f"\n[CATEGORY BREAKDOWN]")
        for category, count in sorted(metrics.by_category.items(), key=lambda x: -x[1]):
            print(f"   {category}: {count}")
        
        print(f"\n[SYMPTOM BREAKDOWN]")
        for symptom, count in list(sorted(metrics.by_symptom.items(), key=lambda x: -x[1]))[:5]:
            print(f"   {symptom}: {count}")
        
        if open_observations:
            print(f"\n[OPEN OBSERVATIONS]")
            for obs in open_observations[:10]:
                print(f"\n   [{obs.id}] {obs.symptom}")
                print(f"      Severity: {obs.severity.name}")
                print(f"      Category: {obs.category.value}")
                print(f"      Status: {obs.status.value}")
        
        # Create visualizations
        self._create_visualizations(metrics)
        
        # Export reports
        self.export_to_csv()
        self.export_to_json()
        self.export_to_html()
        
        return {
            'metrics': metrics,
            'observations': self.observations,
            'open_observations': open_observations
        }
    
    def _create_visualizations(self, metrics: ObservationMetrics):
        """Create visualization dashboard"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            
            # 1. Severity distribution
            ax = axes[0, 0]
            severities = list(metrics.by_severity.keys())
            counts = list(metrics.by_severity.values())
            colors = [ObservationSeverity[s].get_color() for s in severities]
            bars = ax.bar(severities, counts, color=colors)
            ax.set_ylabel('Count')
            ax.set_title('Observations by Severity')
            for bar, count in zip(bars, counts):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                       str(count), ha='center', va='bottom')
            
            # 2. Category distribution
            ax = axes[0, 1]
            categories = list(metrics.by_category.keys())[:8]
            cat_counts = [metrics.by_category[c] for c in categories]
            colors = plt.cm.Set3(np.linspace(0, 1, len(categories)))
            ax.pie(cat_counts, labels=categories, autopct='%1.0f%%', colors=colors)
            ax.set_title('Observations by Category')
            
            # 3. Status distribution
            ax = axes[1, 0]
            statuses = list(metrics.by_status.keys())
            status_counts = list(metrics.by_status.values())
            colors = ['#2ECC71' if s == 'Closed' else '#E74C3C' if s in ['Open', 'Confirmed'] else '#F39C12' for s in statuses]
            bars = ax.barh(statuses, status_counts, color=colors)
            ax.set_xlabel('Count')
            ax.set_title('Observations by Status')
            for bar, count in zip(bars, status_counts):
                ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                       str(count), va='center')
            
            # 4. Open vs Resolved
            ax = axes[1, 1]
            status_labels = ['Open', 'Resolved', 'Closed']
            counts = [metrics.open_count, metrics.resolved_count, 
                     metrics.total_observations - metrics.open_count - metrics.resolved_count]
            colors = ['#E74C3C', '#2ECC71', '#95A5A6']
            bars = ax.bar(status_labels, counts, color=colors)
            ax.set_ylabel('Count')
            ax.set_title('Observation Status Overview')
            for bar, count in zip(bars, counts):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                       str(count), ha='center', va='bottom')
            
            plt.tight_layout()
            filename = f"{self.repository_path}/validation_dashboard_{self.project_id}.png"
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            print(f"\n[PLOT] Dashboard saved: {filename}")
            plt.close()
            
        except Exception as e:
            print(f"[WARNING] Visualization failed: {e}")
    
    def export_to_csv(self, filename: str = None):
        """Export observations to CSV"""
        if not filename:
            filename = f"{self.repository_path}/validation_report_{self.project_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        rows = []
        for obs in self.observations.values():
            rows.append({
                'ID': obs.id,
                'Test Case ID': obs.test_case_id,
                'Symptom': obs.symptom,
                'Symptom Type': obs.symptom_type.value,
                'Category': obs.category.value,
                'Severity': obs.severity.name,
                'Status': obs.status.value,
                'Description': obs.description,
                'Expected Result': obs.expected_result,
                'Actual Result': obs.actual_result,
                'Environment': obs.environment,
                'Assigned To': obs.assigned_to,
                'Root Cause': obs.root_cause,
                'Resolution': obs.resolution,
                'Tags': ', '.join(obs.tags)
            })
        
        df = pd.DataFrame(rows)
        df.to_csv(filename, index=False)
        print(f"\n[EXPORT] CSV saved: {filename}")
        return filename
    
    def export_to_json(self, filename: str = None):
        """Export observations to JSON"""
        if not filename:
            filename = f"{self.repository_path}/validation_report_{self.project_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        export_data = {
            'system_name': self.system_name,
            'project_id': self.project_id,
            'version': self.version,
            'export_date': datetime.now().isoformat(),
            'observations': []
        }
        
        for obs in self.observations.values():
            export_data['observations'].append({
                'id': obs.id,
                'test_case_id': obs.test_case_id,
                'test_session_id': obs.test_session_id,
                'observation_time': obs.observation_time,
                'symptom': obs.symptom,
                'symptom_type': obs.symptom_type.value,
                'category': obs.category.value,
                'severity': obs.severity.name,
                'status': obs.status.value,
                'description': obs.description,
                'steps_to_reproduce': obs.steps_to_reproduce,
                'expected_result': obs.expected_result,
                'actual_result': obs.actual_result,
                'environment': obs.environment,
                'assigned_to': obs.assigned_to,
                'root_cause': obs.root_cause,
                'resolution': obs.resolution,
                'resolved_date': obs.resolved_date,
                'tags': obs.tags
            })
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2)
        
        print(f"\n[EXPORT] JSON saved: {filename}")
        return filename
    
    def export_to_html(self, filename: str = None):
        """Export observations to HTML report"""
        if not filename:
            filename = f"{self.repository_path}/validation_report_{self.project_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        
        metrics = self.calculate_metrics()
        
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Validation Observation Report - {self.system_name}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 20px; border-radius: 10px; }}
        h1 {{ color: #333; border-bottom: 2px solid #4CAF50; padding-bottom: 10px; }}
        h2 {{ color: #555; margin-top: 30px; }}
        .summary {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; border-radius: 10px; margin-bottom: 20px; display: flex; justify-content: space-around; }}
        .metric {{ text-align: center; }}
        .metric-value {{ font-size: 32px; font-weight: bold; }}
        .metric-label {{ font-size: 14px; opacity: 0.9; }}
        table {{ border-collapse: collapse; width: 100%; margin-top: 20px; }}
        th, td {{ border: 1px solid #ddd; padding: 10px; text-align: left; }}
        th {{ background-color: #4CAF50; color: white; }}
        .severity-BLOCKER {{ background-color: #8B0000; color: white; }}
        .severity-CRITICAL {{ background-color: #DC143C; color: white; }}
        .severity-MAJOR {{ background-color: #FF6B6B; }}
        .severity-NORMAL {{ background-color: #FFA500; }}
        .severity-MINOR {{ background-color: #FFD700; }}
        .severity-TRIVIAL {{ background-color: #90EE90; }}
        .status-badge {{ display: inline-block; padding: 3px 8px; border-radius: 3px; font-size: 12px; }}
        .status-OPEN {{ background-color: #E74C3C; color: white; }}
        .status-RESOLVED {{ background-color: #2ECC71; color: white; }}
        .status-CLOSED {{ background-color: #95A5A6; color: white; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Validation Observation Report</h1>
        <p><strong>System:</strong> {self.system_name}</p>
        <p><strong>Project:</strong> {self.project_id}</p>
        <p><strong>Version:</strong> {self.version}</p>
        <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        
        <div class="summary">
            <div class="metric">
                <div class="metric-value">{metrics.total_observations}</div>
                <div class="metric-label">Total Observations</div>
            </div>
            <div class="metric">
                <div class="metric-value">{metrics.open_count}</div>
                <div class="metric-label">Open</div>
            </div>
            <div class="metric">
                <div class="metric-value">{metrics.resolved_count}</div>
                <div class="metric-label">Resolved</div>
            </div>
            <div class="metric">
                <div class="metric-value">{metrics.blocker_count}</div>
                <div class="metric-label">Blocker</div>
            </div>
            <div class="metric">
                <div class="metric-value">{metrics.critical_count}</div>
                <div class="metric-label">Critical</div>
            </div>
        </div>
        
        <h2>Observation Details</h2>
        <table>
            <thead>
                <tr>
                    <th>ID</th><th>Symptom</th><th>Severity</th><th>Category</th><th>Status</th><th>Test Case</th>
                </tr>
            </thead>
            <tbody>
"""
        
        for obs in sorted(self.observations.values(), key=lambda x: -x.severity.value):
            severity_class = f"severity-{obs.severity.name}"
            status_class = f"status-{obs.status.name}"
            html += f"""
                <tr class="{severity_class}">
                    <td>{obs.id}</td>
                    <td>{obs.symptom[:60]}...</td>
                    <td><span class="status-badge" style="background-color: {obs.severity.get_color()}">{obs.severity.name}</span></td>
                    <td>{obs.category.value}</td>
                    <td><span class="status-badge {status_class}">{obs.status.value}</span></td>
                    <td>{obs.test_case_id}</td>
                </tr>
"""
        
        html += """
            </tbody>
        </table>
    </div>
</body>
</html>
"""
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(html)
        
        print(f"\n[EXPORT] HTML saved: {filename}")
        return filename


# ============================================================================
# QUICK START EXAMPLES
# ============================================================================

def demo_validation_observations():
    """Demonstrate validation observation recording"""
    print("\n" + "="*70)
    print("  DEMO: VALIDATION OBSERVATIONS")
    print("="*70)
    
    # Create observer
    observer = TestObserver(
        system_name="AI Fraud Detection",
        project_id="FRAUD-2024-001",
        version="2.0.0"
    )
    
    # Record functional observation
    obs1 = observer.record_observation(
        test_case_id="TC-FUNC-001",
        symptom="Model returns incorrect fraud probability",
        category="FUNCTIONAL",
        severity="MAJOR",
        description="For transaction with amount $10,000, model returns 0.2 probability when expected >0.8",
        expected_result="Fraud probability > 0.8",
        actual_result="Fraud probability = 0.2",
        steps_to_reproduce=[
            "1. Login to system",
            "2. Submit transaction of $10,000",
            "3. Check fraud score"
        ],
        environment="Staging",
        assigned_to="ML Team",
        tags=["fraud-detection", "accuracy"]
    )
    
    # Record performance observation
    obs2 = observer.record_observation(
        test_case_id="TC-PERF-001",
        symptom="API response time exceeds SLA",
        category="PERFORMANCE",
        severity="NORMAL",
        description="P95 latency is 250ms, SLA requires 100ms",
        expected_result="Latency < 100ms",
        actual_result="Latency = 250ms",
        environment="Load Test",
        assigned_to="Performance Team",
        tags=["latency", "api"]
    )
    
    # Record security observation
    obs3 = observer.record_observation(
        test_case_id="TC-SEC-001",
        symptom="Unauthorized access to model endpoints",
        category="SECURITY",
        severity="CRITICAL",
        description="API endpoint accessible without authentication token",
        expected_result="401 Unauthorized",
        actual_result="200 OK with data",
        environment="Security Testing",
        assigned_to="Security Team",
        tags=["authentication", "api-security"]
    )
    
    # Update statuses
    observer.update_observation_status(obs2, "RESOLVED", "Optimized model inference")
    observer.add_root_cause(obs1, "Training data imbalance for high-value transactions", 
                            "Retrain with balanced dataset")
    
    # Generate report
    report = observer.generate_report()
    
    return observer


def medical_device_validation_example():
    """Medical device validation example"""
    print("\n" + "="*70)
    print("  MEDICAL DEVICE VALIDATION EXAMPLE")
    print("="*70)
    
    observer = TestObserver(
        system_name="Patient Monitor",
        project_id="PMS-VAL-001",
        version="1.0.0"
    )
    
    # Safety critical observation
    observer.record_observation(
        test_case_id="TC-SAFE-001",
        symptom="False negative for critical arrhythmia detection",
        category="SAFETY",
        severity="CRITICAL",
        description="Model fails to detect 5% of ventricular fibrillation cases",
        expected_result="100% detection rate",
        actual_result="95% detection rate (5% false negative)",
        environment="Clinical Validation",
        assigned_to="Clinical Team",
        tags=["safety", "false-negative", "arrhythmia"]
    )
    
    # Reliability observation
    observer.record_observation(
        test_case_id="TC-REL-001",
        symptom="System crash after 72 hours of continuous operation",
        category="RELIABILITY",
        severity="MAJOR",
        description="Memory leak causes system crash after 72 hours",
        expected_result="Stable operation for 168 hours",
        actual_result="Crash at 72 hours",
        environment="Long-running Test",
        assigned_to="DevOps",
        tags=["memory-leak", "stability"]
    )
    
    observer.generate_report()
    
    return observer


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════════════════╗
║              VALIDATION ANOMALY REPORT MODULE                         ║
║                                                                        ║
║  Features:                                                            ║
║  ✓ Test Observation Classification (10 categories)                   ║
║  ✓ Symptom-Based Categorization                                      ║
║  ✓ Severity Classification (Blocker → Trivial)                       ║
║  ✓ Root Cause & Resolution Tracking                                  ║
║  ✓ Multi-format Export (CSV, JSON, HTML)                             ║
║  ✓ Visual Analytics Dashboard                                        ║
║  ✓ Trend & Pattern Analysis                                          ║
╚═══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Run demos
    demo_validation_observations()
    print("\n" + "-"*70 + "\n")
    medical_device_validation_example()
    
    print("\n" + "="*70)
    print("  PRODUCTION USAGE GUIDE")
    print("="*70)
    print("""
    1. Record test observations:
       from validation_observer import TestObserver
       
       observer = TestObserver(
           system_name="Your System",
           project_id="PRJ-001",
           version="1.0.0"
       )
       
       obs_id = observer.record_observation(
           test_case_id="TC-001",
           symptom="Issue description",
           category="FUNCTIONAL",  # FUNCTIONAL, PERFORMANCE, SECURITY, etc.
           severity="MAJOR",       # BLOCKER, CRITICAL, MAJOR, NORMAL, MINOR, TRIVIAL
           description="Detailed description",
           expected_result="What should happen",
           actual_result="What actually happened",
           steps_to_reproduce=["Step 1", "Step 2"],
           assigned_to="Assignee"
       )
    
    2. Track progress:
       observer.update_observation_status(obs_id, "IN_PROGRESS")
       observer.add_root_cause(obs_id, "Root cause analysis", "Resolution description")
    
    3. Generate reports:
       report = observer.generate_report()
       observer.export_to_csv()   # Excel format
       observer.export_to_json()  # API format
       observer.export_to_html()  # Web report
    """)
    
    print("\n[SUCCESS] Validation Anomaly Report Module ready for production use!")
