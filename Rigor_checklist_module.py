"""
================================================================================
RIGOR CHECKLISTS MODULE - PRODUCTION READY
================================================================================
Purpose: Generate detailed checklists based on assigned V&V rigor levels

Checklist Categories:
1. Test Data Checklist
2. Requirements Verification Checklist
3. Validation Checklist
4. Data Validation Checklist
5. Model Verification Checklist
6. Training Validation Checklist
7. Model Validation Checklist
8. Performance Validation Checklist
9. Safety Checks Checklist
10. Reliability Checks Checklist

Rigor Levels (R1-R5):
- R5: Maximum Rigor - All items mandatory with evidence
- R4: High Rigor - All items mandatory
- R3: Standard Rigor - Core items mandatory
- R2: Basic Rigor - Essential items only
- R1: Minimal Rigor - Critical items only

Usage:
    checklist_gen = RigorChecklistGenerator(rigor_level="R4", domain="medical")
    checklists = checklist_gen.generate_all_checklists()
================================================================================
"""

import pandas as pd
import numpy as np
import json
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# ENUMS AND DATA CLASSES
# ============================================================================

class RigorLevel(Enum):
    """V&V Rigor levels"""
    R5_MAXIMUM = "R5 - Maximum Rigor"
    R4_HIGH = "R4 - High Rigor"
    R3_STANDARD = "R3 - Standard Rigor"
    R2_BASIC = "R2 - Basic Rigor"
    R1_MINIMAL = "R1 - Minimal Rigor"

class ChecklistStatus(Enum):
    """Checklist item status"""
    PENDING = "Pending"
    IN_PROGRESS = "In Progress"
    COMPLETED = "Completed"
    VERIFIED = "Verified"
    N_A = "Not Applicable"

@dataclass
class ChecklistItem:
    """Individual checklist item"""
    id: str
    category: str
    description: str
    required_for: List[RigorLevel]
    evidence_required: bool
    estimated_effort: str  # hours
    status: ChecklistStatus = ChecklistStatus.PENDING
    notes: str = ""
    completion_date: str = ""

@dataclass
class Checklist:
    """Complete checklist for a category"""
    name: str
    rigor_level: RigorLevel
    items: List[ChecklistItem]
    total_items: int
    mandatory_items: int
    estimated_hours: float
    generated_date: str = field(default_factory=lambda: datetime.now().isoformat())

# ============================================================================
# CHECKLIST ITEMS DATABASE
# ============================================================================

# Test Data Checklist Items
TEST_DATA_ITEMS = [
    ChecklistItem("TD-001", "Test Data", "Data completeness check - all required features present",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD, RigorLevel.R2_BASIC],
                  True, "2-4"),
    ChecklistItem("TD-002", "Test Data", "Data quality validation - no missing values",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD, RigorLevel.R2_BASIC],
                  True, "2-4"),
    ChecklistItem("TD-003", "Test Data", "Data balance check - class distribution analysis",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "1-3"),
    ChecklistItem("TD-004", "Test Data", "Statistical analysis of data distributions",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "3-6"),
    ChecklistItem("TD-005", "Test Data", "Cross-validation split validation (k-fold)",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "2-4"),
    ChecklistItem("TD-006", "Test Data", "Test data independence from training data",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "4-8"),
    ChecklistItem("TD-007", "Test Data", "Edge case coverage analysis",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "3-6"),
    ChecklistItem("TD-008", "Test Data", "Data drift detection baseline",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "4-8"),
]

# Requirements Verification Checklist Items
REQUIREMENTS_ITEMS = [
    ChecklistItem("REQ-001", "Requirements", "Requirements completeness review",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD, RigorLevel.R2_BASIC],
                  True, "4-8"),
    ChecklistItem("REQ-002", "Requirements", "Requirements traceability matrix",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "8-16"),
    ChecklistItem("REQ-003", "Requirements", "Requirements testability assessment",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "4-8"),
    ChecklistItem("REQ-004", "Requirements", "Non-functional requirements coverage",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "6-12"),
    ChecklistItem("REQ-005", "Requirements", "Safety requirements identification",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "4-8"),
    ChecklistItem("REQ-006", "Requirements", "Requirements version control check",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD, RigorLevel.R2_BASIC],
                  True, "2-4"),
    ChecklistItem("REQ-007", "Requirements", "Stakeholder requirements validation",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "8-16"),
    ChecklistItem("REQ-008", "Requirements", "Requirements change management process",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "4-8"),
]

# Validation Checklist Items
VALIDATION_ITEMS = [
    ChecklistItem("VAL-001", "Validation", "Functional validation test suite",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD, RigorLevel.R2_BASIC],
                  True, "8-16"),
    ChecklistItem("VAL-002", "Validation", "End-to-end scenario testing",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "8-16"),
    ChecklistItem("VAL-003", "Validation", "User acceptance testing (UAT)",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "8-16"),
    ChecklistItem("VAL-004", "Validation", "Edge case validation",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "6-12"),
    ChecklistItem("VAL-005", "Validation", "Regression validation suite",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "4-8"),
    ChecklistItem("VAL-006", "Validation", "Integration validation with external systems",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "8-16"),
]

# Data Validation Checklist Items
DATA_VALIDATION_ITEMS = [
    ChecklistItem("DV-001", "Data Validation", "Data source reliability assessment",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "4-8"),
    ChecklistItem("DV-002", "Data Validation", "Data labeling accuracy check",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "8-16"),
    ChecklistItem("DV-003", "Data Validation", "Data preprocessing validation",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "4-8"),
    ChecklistItem("DV-004", "Data Validation", "Data bias detection",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "6-12"),
    ChecklistItem("DV-005", "Data Validation", "Data completeness verification",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD, RigorLevel.R2_BASIC],
                  True, "2-4"),
    ChecklistItem("DV-006", "Data Validation", "Data anomaly detection",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "4-8"),
    ChecklistItem("DV-007", "Data Validation", "Data version control check",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "2-4"),
]

# Model Verification Checklist Items
MODEL_VERIFICATION_ITEMS = [
    ChecklistItem("MV-001", "Model Verification", "Model architecture review",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "4-8"),
    ChecklistItem("MV-002", "Model Verification", "Hyperparameter validation",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "4-8"),
    ChecklistItem("MV-003", "Model Verification", "Model complexity analysis",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "4-8"),
    ChecklistItem("MV-004", "Model Verification", "Model interpretability assessment",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "6-12"),
    ChecklistItem("MV-005", "Model Verification", "Model documentation completeness",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD, RigorLevel.R2_BASIC],
                  True, "2-4"),
]

# Training Validation Checklist Items
TRAINING_VALIDATION_ITEMS = [
    ChecklistItem("TV-001", "Training Validation", "Training convergence analysis",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "4-8"),
    ChecklistItem("TV-002", "Training Validation", "Overfitting detection",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD, RigorLevel.R2_BASIC],
                  True, "2-4"),
    ChecklistItem("TV-003", "Training Validation", "Cross-validation results",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "4-8"),
    ChecklistItem("TV-004", "Training Validation", "Learning curve analysis",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "3-6"),
    ChecklistItem("TV-005", "Training Validation", "Training data quality impact",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "6-12"),
]

# Model Validation Checklist Items
MODEL_VALIDATION_ITEMS = [
    ChecklistItem("MDV-001", "Model Validation", "Accuracy/Precision/Recall validation",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD, RigorLevel.R2_BASIC],
                  True, "2-4"),
    ChecklistItem("MDV-002", "Model Validation", "Confusion matrix analysis",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "2-4"),
    ChecklistItem("MDV-003", "Model Validation", "ROC/AUC analysis",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "2-4"),
    ChecklistItem("MDV-004", "Model Validation", "Class-wise performance analysis",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "4-8"),
    ChecklistItem("MDV-005", "Model Validation", "Model calibration check",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "3-6"),
]

# Performance Validation Checklist Items
PERFORMANCE_ITEMS = [
    ChecklistItem("PERF-001", "Performance", "Inference latency validation",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD, RigorLevel.R2_BASIC],
                  True, "2-4"),
    ChecklistItem("PERF-002", "Performance", "Throughput testing",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "4-8"),
    ChecklistItem("PERF-003", "Performance", "Resource usage monitoring (CPU/Memory)",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "2-4"),
    ChecklistItem("PERF-004", "Performance", "Scalability testing",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "8-16"),
    ChecklistItem("PERF-005", "Performance", "Load testing under peak conditions",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "6-12"),
    ChecklistItem("PERF-006", "Performance", "Long-running stability test",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "8-16"),
]

# Safety Checks Checklist Items
SAFETY_ITEMS = [
    ChecklistItem("SAF-001", "Safety", "Hazard analysis (FMEA/FTA)",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "8-16"),
    ChecklistItem("SAF-002", "Safety", "Safety requirements verification",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "4-8"),
    ChecklistItem("SAF-003", "Safety", "Fail-safe mechanism validation",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "6-12"),
    ChecklistItem("SAF-004", "Safety", "Safety case documentation",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "8-16"),
    ChecklistItem("SAF-005", "Safety", "Safety standard compliance check (ISO, IEC)",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "6-12"),
    ChecklistItem("SAF-006", "Safety", "Safety-critical function testing",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "8-16"),
]

# Reliability Checks Checklist Items
RELIABILITY_ITEMS = [
    ChecklistItem("REL-001", "Reliability", "System uptime validation",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "2-4"),
    ChecklistItem("REL-002", "Reliability", "Mean Time Between Failures (MTBF) analysis",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "4-8"),
    ChecklistItem("REL-003", "Reliability", "Disaster recovery testing",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "6-12"),
    ChecklistItem("REL-004", "Reliability", "Backup and restore validation",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH, RigorLevel.R3_STANDARD],
                  True, "4-8"),
    ChecklistItem("REL-005", "Reliability", "Fault tolerance testing",
                  [RigorLevel.R5_MAXIMUM, RigorLevel.R4_HIGH],
                  True, "8-16"),
]

# ============================================================================
# RIGOR CHECKLIST GENERATOR CLASS
# ============================================================================

class RigorChecklistGenerator:
    """
    Generates comprehensive V&V checklists based on rigor level
    """
    
    def __init__(self, rigor_level: str = "R3",
                 application_domain: str = "general",
                 system_name: str = "AI System",
                 include_estimates: bool = True,
                 output_format: str = "detailed"):
        """
        Initialize Rigor Checklist Generator
        
        Parameters:
        -----------
        rigor_level : str
            'R1', 'R2', 'R3', 'R4', 'R5'
        application_domain : str
            'medical', 'automotive', 'aerospace', 'financial', 'general'
        system_name : str
            Name of the system
        include_estimates : bool
            Include effort estimates in checklist
        output_format : str
            'detailed', 'concise', 'executive'
        """
        print("="*70)
        print("  RIGOR CHECKLISTS MODULE - PRODUCTION READY")
        print("="*70)
        
        self.rigor_level = self._get_rigor_level(rigor_level)
        self.application_domain = application_domain
        self.system_name = system_name
        self.include_estimates = include_estimates
        self.output_format = output_format
        
        # Store all checklists
        self.checklists = {}
        
        # All checklist categories
        self.checklist_categories = {
            'test_data': TEST_DATA_ITEMS,
            'requirements': REQUIREMENTS_ITEMS,
            'validation': VALIDATION_ITEMS,
            'data_validation': DATA_VALIDATION_ITEMS,
            'model_verification': MODEL_VERIFICATION_ITEMS,
            'training_validation': TRAINING_VALIDATION_ITEMS,
            'model_validation': MODEL_VALIDATION_ITEMS,
            'performance': PERFORMANCE_ITEMS,
            'safety': SAFETY_ITEMS,
            'reliability': RELIABILITY_ITEMS
        }
        
        print(f"\n[INIT] Rigor Checklist Generator ready")
        print(f"[SYSTEM] {system_name}")
        print(f"[RIGOR] {self.rigor_level.value}")
        print(f"[DOMAIN] {application_domain.upper()}")
        print(f"[CATEGORIES] {len(self.checklist_categories)} checklists available")
    
    def _get_rigor_level(self, level_str: str) -> RigorLevel:
        """Convert string to RigorLevel enum"""
        mapping = {
            'R1': RigorLevel.R1_MINIMAL,
            'R2': RigorLevel.R2_BASIC,
            'R3': RigorLevel.R3_STANDARD,
            'R4': RigorLevel.R4_HIGH,
            'R5': RigorLevel.R5_MAXIMUM
        }
        return mapping.get(level_str.upper(), RigorLevel.R3_STANDARD)
    
    def _is_required_for_rigor(self, item: ChecklistItem) -> bool:
        """Check if checklist item is required for current rigor level"""
        return self.rigor_level in item.required_for
    
    def generate_checklist(self, category: str) -> Checklist:
        """
        Generate checklist for a specific category
        
        Parameters:
        -----------
        category : str
            'test_data', 'requirements', 'validation', 'data_validation',
            'model_verification', 'training_validation', 'model_validation',
            'performance', 'safety', 'reliability'
        """
        if category not in self.checklist_categories:
            raise ValueError(f"Unknown category: {category}")
        
        items = self.checklist_categories[category]
        required_items = [item for item in items if self._is_required_for_rigor(item)]
        
        total_hours = sum(float(item.estimated_effort.split('-')[0]) for item in required_items)
        
        checklist = Checklist(
            name=category.replace('_', ' ').title(),
            rigor_level=self.rigor_level,
            items=required_items,
            total_items=len(required_items),
            mandatory_items=len(required_items),
            estimated_hours=total_hours
        )
        
        return checklist
    
    def generate_all_checklists(self) -> Dict[str, Checklist]:
        """
        Generate all checklists for all categories
        """
        print("\n" + "="*70)
        print("  GENERATING CHECKLISTS")
        print("="*70)
        
        for category in self.checklist_categories.keys():
            checklist = self.generate_checklist(category)
            self.checklists[category] = checklist
            
            print(f"\n[{checklist.name}]")
            print(f"   Items: {checklist.total_items}")
            print(f"   Estimated Hours: {checklist.estimated_hours:.1f}h")
        
        # Calculate total effort
        total_effort = sum(c.estimated_hours for c in self.checklists.values())
        
        print(f"\n[TOTAL EFFORT SUMMARY]")
        print(f"   Total Checklist Items: {sum(c.total_items for c in self.checklists.values())}")
        print(f"   Total Estimated Hours: {total_effort:.1f}h")
        print(f"   Estimated Person-Weeks: {total_effort/40:.1f} weeks")
        
        return self.checklists
    
    def export_checklist_to_markdown(self, category: str = None) -> str:
        """
        Export checklist to Markdown format
        
        Parameters:
        -----------
        category : str or None
            Specific category or all categories
        """
        markdown = []
        
        markdown.append(f"# V&V Checklists for {self.system_name}\n")
        markdown.append(f"**Rigor Level:** {self.rigor_level.value}")
        markdown.append(f"**Domain:** {self.application_domain.upper()}")
        markdown.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        markdown.append("---\n")
        
        categories_to_export = [category] if category else self.checklists.keys()
        
        for cat_name in categories_to_export:
            if cat_name not in self.checklists:
                continue
            
            checklist = self.checklists[cat_name]
            
            markdown.append(f"## {checklist.name} Checklist\n")
            markdown.append(f"**Rigor Level:** {checklist.rigor_level.value}")
            markdown.append(f"**Total Items:** {checklist.total_items}")
            markdown.append(f"**Estimated Effort:** {checklist.estimated_hours:.1f} hours\n")
            
            markdown.append("| ID | Description | Required | Evidence | Effort | Status |")
            markdown.append("|-----|-------------|----------|----------|--------|--------|")
            
            for item in checklist.items:
                required = "Yes" if self._is_required_for_rigor(item) else "No"
                evidence = "Required" if item.evidence_required else "Optional"
                
                markdown.append(f"| {item.id} | {item.description} | {required} | {evidence} | {item.estimated_effort}h | ☐ |")
            
            markdown.append("\n---\n")
        
        return "\n".join(markdown)
    
    def export_checklist_to_csv(self, filename: str = None):
        """
        Export checklists to CSV file
        """
        if not filename:
            filename = f"vnv_checklists_{self.system_name.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        rows = []
        for category, checklist in self.checklists.items():
            for item in checklist.items:
                rows.append({
                    'Category': checklist.name,
                    'ID': item.id,
                    'Description': item.description,
                    'Required': 'Yes' if self._is_required_for_rigor(item) else 'No',
                    'Evidence Required': 'Yes' if item.evidence_required else 'No',
                    'Estimated Effort (hours)': item.estimated_effort,
                    'Status': item.status.value,
                    'Notes': item.notes
                })
        
        df = pd.DataFrame(rows)
        df.to_csv(filename, index=False)
        print(f"\n[EXPORT] CSV saved: {filename}")
        return filename
    
    def export_checklist_to_json(self, filename: str = None):
        """
        Export checklists to JSON file
        """
        if not filename:
            filename = f"vnv_checklists_{self.system_name.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        export_data = {
            'system_name': self.system_name,
            'rigor_level': self.rigor_level.value,
            'domain': self.application_domain,
            'generated_date': datetime.now().isoformat(),
            'checklists': {}
        }
        
        for category, checklist in self.checklists.items():
            export_data['checklists'][category] = {
                'name': checklist.name,
                'total_items': checklist.total_items,
                'estimated_hours': checklist.estimated_hours,
                'items': [
                    {
                        'id': item.id,
                        'description': item.description,
                        'required': self._is_required_for_rigor(item),
                        'evidence_required': item.evidence_required,
                        'estimated_effort': item.estimated_effort,
                        'status': item.status.value
                    }
                    for item in checklist.items
                ]
            }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2)
        
        print(f"\n[EXPORT] JSON saved: {filename}")
        return filename
    
    def generate_executive_summary(self) -> Dict[str, Any]:
        """
        Generate executive summary of checklists
        """
        total_items = sum(c.total_items for c in self.checklists.values())
        total_hours = sum(c.estimated_hours for c in self.checklists.values())
        
        summary = {
            'system_name': self.system_name,
            'rigor_level': self.rigor_level.value,
            'domain': self.application_domain,
            'total_checklists': len(self.checklists),
            'total_items': total_items,
            'total_estimated_hours': total_hours,
            'estimated_weeks': total_hours / 40,
            'recommended_team_size': max(1, int(total_hours / (4 * 40))),
            'checklist_summary': {}
        }
        
        for category, checklist in self.checklists.items():
            summary['checklist_summary'][category] = {
                'name': checklist.name,
                'items': checklist.total_items,
                'hours': checklist.estimated_hours
            }
        
        return summary
    
    def create_visualization(self):
        """
        Create visualization of checklist effort distribution
        """
        try:
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            
            # 1. Effort distribution by category
            ax = axes[0]
            categories = [c.name for c in self.checklists.values()]
            hours = [c.estimated_hours for c in self.checklists.values()]
            colors = plt.cm.viridis(np.linspace(0, 1, len(categories)))
            bars = ax.barh(categories, hours, color=colors)
            ax.set_xlabel('Estimated Hours')
            ax.set_title('V&V Effort by Checklist Category')
            for bar, hour in zip(bars, hours):
                ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                       f'{hour:.0f}h', va='center')
            
            # 2. Items per category
            ax = axes[1]
            items_count = [c.total_items for c in self.checklists.values()]
            bars = ax.barh(categories, items_count, color=colors)
            ax.set_xlabel('Number of Items')
            ax.set_title('Checklist Items by Category')
            for bar, count in zip(bars, items_count):
                ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2,
                       f'{count}', va='center')
            
            plt.tight_layout()
            filename = f"vnv_checklist_effort_{self.system_name.replace(' ', '_')}.png"
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            print(f"\n[PLOT] Visualization saved: {filename}")
            plt.close()
            
        except Exception as e:
            print(f"[WARNING] Visualization failed: {e}")
    
    def generate_report(self):
        """
        Generate comprehensive report with all checklists
        """
        print("\n" + "="*70)
        print("  RIGOR CHECKLISTS REPORT")
        print("="*70)
        
        summary = self.generate_executive_summary()
        
        print(f"\n[EXECUTIVE SUMMARY]")
        print(f"   System: {summary['system_name']}")
        print(f"   Rigor Level: {summary['rigor_level']}")
        print(f"   Domain: {summary['domain']}")
        print(f"   Total Checklist Items: {summary['total_items']}")
        print(f"   Total Estimated Effort: {summary['total_estimated_hours']:.0f} hours")
        print(f"   Estimated Duration: {summary['estimated_weeks']:.1f} weeks")
        print(f"   Recommended Team Size: {summary['recommended_team_size']} people")
        
        print(f"\n[CHECKLIST BREAKDOWN]")
        for cat_name, cat_summary in summary['checklist_summary'].items():
            print(f"   {cat_summary['name']}: {cat_summary['items']} items ({cat_summary['hours']:.0f}h)")
        
        # Save reports
        self.export_checklist_to_csv()
        self.export_checklist_to_json()
        
        # Markdown report
        markdown = self.export_checklist_to_markdown()
        md_filename = f"vnv_checklists_{self.system_name.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        with open(md_filename, 'w', encoding='utf-8') as f:
            f.write(markdown)
        print(f"\n[EXPORT] Markdown saved: {md_filename}")
        
        # Create visualization
        self.create_visualization()
        
        return summary
    
    def run_generation(self):
        """
        Run complete checklist generation
        """
        print("\n" + "📋"*35)
        print("  STARTING CHECKLIST GENERATION")
        print("📋"*35)
        
        # Generate all checklists
        self.generate_all_checklists()
        
        # Generate report
        summary = self.generate_report()
        
        print("\n" + "📋"*35)
        print("  CHECKLIST GENERATION COMPLETE")
        print("📋"*35)
        
        return self.checklists, summary


# ============================================================================
# QUICK START EXAMPLES
# ============================================================================

def medical_device_example():
    """Medical device rigor checklists example"""
    print("\n" + "="*70)
    print("  MEDICAL DEVICE EXAMPLE (R5 - Maximum Rigor)")
    print("="*70)
    
    generator = RigorChecklistGenerator(
        rigor_level="R5",
        application_domain="medical",
        system_name="Patient Monitoring System",
        include_estimates=True,
        output_format="detailed"
    )
    
    checklists, summary = generator.run_generation()
    
    return generator


def automotive_example():
    """Automotive V&V checklists example"""
    print("\n" + "="*70)
    print("  AUTOMOTIVE EXAMPLE (R4 - High Rigor)")
    print("="*70)
    
    generator = RigorChecklistGenerator(
        rigor_level="R4",
        application_domain="automotive",
        system_name="ADAS Controller",
        include_estimates=True,
        output_format="detailed"
    )
    
    checklists, summary = generator.run_generation()
    
    return generator


def financial_example():
    """Financial system checklists example"""
    print("\n" + "="*70)
    print("  FINANCIAL EXAMPLE (R3 - Standard Rigor)")
    print("="*70)
    
    generator = RigorChecklistGenerator(
        rigor_level="R3",
        application_domain="financial",
        system_name="Fraud Detection Engine",
        include_estimates=True,
        output_format="standard"
    )
    
    checklists, summary = generator.run_generation()
    
    return generator


def general_app_example():
    """General application checklists example"""
    print("\n" + "="*70)
    print("  GENERAL APPLICATION EXAMPLE (R2 - Basic Rigor)")
    print("="*70)
    
    generator = RigorChecklistGenerator(
        rigor_level="R2",
        application_domain="general",
        system_name="Recommendation Engine",
        include_estimates=True,
        output_format="concise"
    )
    
    checklists, summary = generator.run_generation()
    
    return generator


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════════════════╗
║                    RIGOR CHECKLISTS MODULE                            ║
║                                                                        ║
║  Generates comprehensive V&V checklists based on rigor level:        ║
║  📋 R5 - Maximum Rigor: Full checklists with evidence                ║
║  📋 R4 - High Rigor: Comprehensive checklists                        ║
║  📋 R3 - Standard Rigor: Core checklists                             ║
║  📋 R2 - Basic Rigor: Essential checklists                           ║
║  📋 R1 - Minimal Rigor: Critical checklists only                     ║
║                                                                        ║
║  Checklist Categories:                                                ║
║  ✓ Test Data ✓ Requirements ✓ Validation ✓ Data Validation          ║
║  ✓ Model Verification ✓ Training Validation ✓ Model Validation      ║
║  ✓ Performance ✓ Safety ✓ Reliability                                ║
╚═══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Run examples
    medical_device_example()
    print("\n" + "-"*70 + "\n")
    automotive_example()
    print("\n" + "-"*70 + "\n")
    financial_example()
    print("\n" + "-"*70 + "\n")
    general_app_example()
    
    print("\n" + "="*70)
    print("  PRODUCTION USAGE GUIDE")
    print("="*70)
    print("""
    1. Generate V&V checklists:
       from rigor_checklists import RigorChecklistGenerator
       
       generator = RigorChecklistGenerator(
           rigor_level="R4",              # R1-R5
           application_domain="medical",  # medical, automotive, financial, general
           system_name="Your System"
       )
       
       checklists, summary = generator.run_generation()
    
    2. Export formats:
       generator.export_checklist_to_csv()      # CSV format
       generator.export_checklist_to_json()     # JSON format
       generator.export_checklist_to_markdown() # Markdown format
    
    3. Review outputs:
       - vnv_checklists_*.csv - Spreadsheet format
       - vnv_checklists_*.json - JSON format
       - vnv_checklists_*.md - Markdown report
       - vnv_checklist_effort_*.png - Visualization
    """)
    
    print("\n[SUCCESS] Rigor Checklists Module ready for production use!")
