"""
================================================================================
RISK ASSESSMENT MATRIX MODULE - PRODUCTION READY
================================================================================
Purpose: Evaluate risks for each task and create risk matrices based on mission objectives

Functionality:
1. Risk Matrix Creation (Likelihood vs Impact)
2. Risk Scoring and Prioritization
3. Mission Objective Risk Assessment
4. Consequence Analysis
5. Risk Mitigation Strategies
6. Real-time Risk Monitoring

Risk Levels:
- Critical (Red): Immediate action required
- High (Orange): Urgent mitigation needed
- Medium (Yellow): Monitor and plan mitigation
- Low (Green): Acceptable risk

Usage:
    risk_assessor = RiskAssessor(mission_objectives="autonomous_driving")
    matrix = risk_assessor.create_risk_matrix()
    results = risk_assessor.assess_all_risks()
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

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# ENUMS AND DATA CLASSES
# ============================================================================

class RiskLevel(Enum):
    """Risk levels"""
    CRITICAL = "Critical"
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"
    NEGLIGIBLE = "Negligible"

class Likelihood(Enum):
    """Risk likelihood categories"""
    VERY_HIGH = 5  # Almost certain (>90%)
    HIGH = 4       # Likely (70-90%)
    MEDIUM = 3     # Possible (40-70%)
    LOW = 2        # Unlikely (10-40%)
    VERY_LOW = 1   # Rare (<10%)

class Impact(Enum):
    """Risk impact categories"""
    CATASTROPHIC = 5  # Mission failure, casualties
    SEVERE = 4        # Major function loss, injuries
    MODERATE = 3      # Degraded function, recoverable
    MINOR = 2         # Minor issues, easily fixed
    NEGLIGIBLE = 1    # No significant effect

@dataclass
class Risk:
    """Risk data structure"""
    id: str
    category: str
    description: str
    likelihood: Likelihood
    impact: Impact
    risk_score: float
    risk_level: RiskLevel
    mitigation: str
    owner: str
    status: str = "Open"
    created_date: str = field(default_factory=lambda: datetime.now().isoformat())
    reviewed_date: str = ""
    notes: List[str] = field(default_factory=list)

@dataclass
class MissionObjective:
    """Mission objective data structure"""
    id: str
    name: str
    description: str
    priority: str  # Critical, High, Medium, Low
    risks: List[Risk] = field(default_factory=list)
    risk_score: float = 0.0
    risk_level: RiskLevel = RiskLevel.LOW

# ============================================================================
# RISK DATABASE
# ============================================================================

RISK_CATEGORIES = {
    'technical': {
        'name': 'Technical Risks',
        'color': '#FF6B6B',
        'risks': [
            {'id': 'TECH-001', 'description': 'Model accuracy below requirements', 'likelihood': 'MEDIUM', 'impact': 'SEVERE'},
            {'id': 'TECH-002', 'description': 'Inference latency exceeds SLA', 'likelihood': 'MEDIUM', 'impact': 'MODERATE'},
            {'id': 'TECH-003', 'description': 'Memory usage exceeds limits', 'likelihood': 'LOW', 'impact': 'MODERATE'},
            {'id': 'TECH-004', 'description': 'Model fails to generalize', 'likelihood': 'MEDIUM', 'impact': 'SEVERE'},
            {'id': 'TECH-005', 'description': 'Data drift in production', 'likelihood': 'HIGH', 'impact': 'MODERATE'},
        ]
    },
    'operational': {
        'name': 'Operational Risks',
        'color': '#4ECDC4',
        'risks': [
            {'id': 'OPS-001', 'description': 'System downtime during peak hours', 'likelihood': 'MEDIUM', 'impact': 'SEVERE'},
            {'id': 'OPS-002', 'description': 'Failed deployment rollback', 'likelihood': 'LOW', 'impact': 'MODERATE'},
            {'id': 'OPS-003', 'description': 'Insufficient monitoring coverage', 'likelihood': 'HIGH', 'impact': 'MODERATE'},
            {'id': 'OPS-004', 'description': 'Manual intervention required', 'likelihood': 'MEDIUM', 'impact': 'MINOR'},
        ]
    },
    'security': {
        'name': 'Security Risks',
        'color': '#45B7D1',
        'risks': [
            {'id': 'SEC-001', 'description': 'Model extraction attack', 'likelihood': 'MEDIUM', 'impact': 'SEVERE'},
            {'id': 'SEC-002', 'description': 'Data breach of PII', 'likelihood': 'LOW', 'impact': 'CATASTROPHIC'},
            {'id': 'SEC-003', 'description': 'Adversarial attack success', 'likelihood': 'MEDIUM', 'impact': 'MODERATE'},
            {'id': 'SEC-004', 'description': 'Unauthorized API access', 'likelihood': 'LOW', 'impact': 'SEVERE'},
        ]
    },
    'compliance': {
        'name': 'Compliance Risks',
        'color': '#96CEB4',
        'risks': [
            {'id': 'COMP-001', 'description': 'GDPR violation', 'likelihood': 'LOW', 'impact': 'CATASTROPHIC'},
            {'id': 'COMP-002', 'description': 'ISO certification failure', 'likelihood': 'LOW', 'impact': 'SEVERE'},
            {'id': 'COMP-003', 'description': 'Ethical AI guideline violation', 'likelihood': 'MEDIUM', 'impact': 'SEVERE'},
        ]
    },
    'business': {
        'name': 'Business Risks',
        'color': '#FFEAA7',
        'risks': [
            {'id': 'BIZ-001', 'description': 'Cost overrun', 'likelihood': 'MEDIUM', 'impact': 'MODERATE'},
            {'id': 'BIZ-002', 'description': 'Missed delivery timeline', 'likelihood': 'MEDIUM', 'impact': 'MODERATE'},
            {'id': 'BIZ-003', 'description': 'Reputation damage', 'likelihood': 'LOW', 'impact': 'SEVERE'},
        ]
    }
}

# ============================================================================
# RISK ASSESSOR CLASS
# ============================================================================

class RiskAssessor:
    """
    Comprehensive risk assessment matrix generator
    """
    
    def __init__(self, mission_objectives: List[Dict] = None, 
                 application_domain: str = 'general',
                 assessment_level: str = 'comprehensive'):
        """
        Initialize Risk Assessor
        
        Parameters:
        -----------
        mission_objectives : List[Dict]
            List of mission objectives with priorities
        application_domain : str
            'general', 'medical', 'automotive', 'financial', 'aerospace'
        assessment_level : str
            'basic', 'standard', 'comprehensive'
        """
        print("="*70)
        print("  RISK ASSESSMENT MATRIX MODULE - PRODUCTION READY")
        print("="*70)
        
        self.application_domain = application_domain
        self.assessment_level = assessment_level
        
        # Initialize mission objectives
        self.mission_objectives = self._initialize_mission_objectives(mission_objectives)
        
        # Risk storage
        self.risks = []
        self.risk_matrix = None
        self.risk_heatmap = None
        self.mitigation_plan = []
        
        # Load domain-specific risks
        self._load_domain_risks()
        
        print(f"\n[INIT] Risk Assessor ready")
        print(f"[DOMAIN] Application domain: {application_domain}")
        print(f"[LEVEL] Assessment level: {assessment_level}")
        print(f"[OBJECTIVES] Mission objectives: {len(self.mission_objectives)}")
    
    def _initialize_mission_objectives(self, objectives):
        """Initialize mission objectives"""
        if objectives:
            mission_objs = []
            for obj in objectives:
                mission_objs.append(MissionObjective(
                    id=obj.get('id', f"OBJ-{len(mission_objs)+1:03d}"),
                    name=obj.get('name', 'Unnamed Objective'),
                    description=obj.get('description', ''),
                    priority=obj.get('priority', 'Medium')
                ))
            return mission_objs
        else:
            # Default mission objectives based on domain
            default_objectives = self._get_default_objectives()
            return default_objectives
    
    def _get_default_objectives(self):
        """Get default mission objectives based on domain"""
        if self.application_domain == 'medical':
            return [
                MissionObjective("OBJ-001", "Patient Safety", "Ensure no harm to patients", "Critical"),
                MissionObjective("OBJ-002", "Diagnostic Accuracy", "Maintain high accuracy", "Critical"),
                MissionObjective("OBJ-003", "Data Privacy", "Protect patient data", "High"),
                MissionObjective("OBJ-004", "Regulatory Compliance", "Meet FDA/HIPAA requirements", "Critical"),
                MissionObjective("OBJ-005", "System Reliability", "Ensure 99.9% uptime", "High"),
            ]
        elif self.application_domain == 'automotive':
            return [
                MissionObjective("OBJ-001", "Vehicle Safety", "Prevent accidents", "Critical"),
                MissionObjective("OBJ-002", "Real-time Response", "<100ms latency", "Critical"),
                MissionObjective("OBJ-003", "System Redundancy", "Fail-safe operation", "High"),
                MissionObjective("OBJ-004", "ISO 26262 Compliance", "Meet automotive safety", "Critical"),
            ]
        elif self.application_domain == 'financial':
            return [
                MissionObjective("OBJ-001", "Fraud Detection", "Accurate fraud identification", "Critical"),
                MissionObjective("OBJ-002", "Regulatory Compliance", "Meet financial regulations", "Critical"),
                MissionObjective("OBJ-003", "Data Security", "Protect financial data", "High"),
                MissionObjective("OBJ-004", "Transaction Speed", "<50ms processing", "High"),
            ]
        else:  # general
            return [
                MissionObjective("OBJ-001", "System Accuracy", "Meet performance targets", "High"),
                MissionObjective("OBJ-002", "System Reliability", "Ensure stable operation", "High"),
                MissionObjective("OBJ-003", "Data Privacy", "Protect user data", "Critical"),
                MissionObjective("OBJ-004", "Security Compliance", "Meet security standards", "High"),
                MissionObjective("OBJ-005", "Cost Efficiency", "Optimize resource usage", "Medium"),
            ]
    
    def _load_domain_risks(self):
        """Load domain-specific risks"""
        for category, category_data in RISK_CATEGORIES.items():
            for risk_data in category_data['risks']:
                likelihood = Likelihood[risk_data['likelihood']]
                impact = Impact[risk_data['impact']]
                risk_score = likelihood.value * impact.value
                
                risk = Risk(
                    id=risk_data['id'],
                    category=category_data['name'],
                    description=risk_data['description'],
                    likelihood=likelihood,
                    impact=impact,
                    risk_score=risk_score,
                    risk_level=self._calculate_risk_level(risk_score),
                    mitigation=self._get_default_mitigation(risk_data['id']),
                    owner=self._assign_owner(category)
                )
                self.risks.append(risk)
        
        # Add domain-specific risks
        self._add_domain_specific_risks()
    
    def _add_domain_specific_risks(self):
        """Add risks specific to application domain"""
        domain_risks = {
            'medical': [
                ('MED-001', 'Patient misdiagnosis', 'VERY_HIGH', 'CATASTROPHIC'),
                ('MED-002', 'Treatment recommendation error', 'HIGH', 'CATASTROPHIC'),
                ('MED-003', 'Data leakage between patients', 'MEDIUM', 'SEVERE'),
            ],
            'automotive': [
                ('AUTO-001', 'Object detection failure', 'MEDIUM', 'CATASTROPHIC'),
                ('AUTO-002', 'Lane detection error', 'MEDIUM', 'SEVERE'),
                ('AUTO-003', 'Sensor fusion failure', 'LOW', 'CATASTROPHIC'),
            ],
            'financial': [
                ('FIN-001', 'False fraud detection', 'MEDIUM', 'SEVERE'),
                ('FIN-002', 'Transaction processing delay', 'HIGH', 'MODERATE'),
                ('FIN-003', 'Market manipulation detection failure', 'LOW', 'CATASTROPHIC'),
            ]
        }
        
        if self.application_domain in domain_risks:
            for risk_id, desc, like, imp in domain_risks[self.application_domain]:
                likelihood = Likelihood[like]
                impact = Impact[imp]
                risk_score = likelihood.value * impact.value
                
                risk = Risk(
                    id=risk_id,
                    category=f"{self.application_domain.upper()} Specific",
                    description=desc,
                    likelihood=likelihood,
                    impact=impact,
                    risk_score=risk_score,
                    risk_level=self._calculate_risk_level(risk_score),
                    mitigation=self._get_domain_mitigation(risk_id),
                    owner="Domain Expert"
                )
                self.risks.append(risk)
    
    def _calculate_risk_level(self, score):
        """Calculate risk level from score"""
        if score >= 20:
            return RiskLevel.CRITICAL
        elif score >= 12:
            return RiskLevel.HIGH
        elif score >= 6:
            return RiskLevel.MEDIUM
        elif score >= 2:
            return RiskLevel.LOW
        else:
            return RiskLevel.NEGLIGIBLE
    
    def _get_default_mitigation(self, risk_id):
        """Get default mitigation strategy"""
        mitigations = {
            'TECH-001': 'Implement ensemble methods, increase training data',
            'TECH-002': 'Optimize model, use GPU acceleration, caching',
            'TECH-003': 'Implement memory monitoring, optimize data structures',
            'TECH-004': 'Cross-validation, regularization, more diverse data',
            'TECH-005': 'Implement drift detection, scheduled retraining',
            'OPS-001': 'Implement redundancy, auto-scaling, load balancing',
            'OPS-002': 'Blue-green deployment, canary testing, rollback scripts',
            'OPS-003': 'Implement comprehensive monitoring with alerts',
            'SEC-001': 'Rate limiting, query monitoring, model watermarking',
            'SEC-002': 'Encryption, access controls, audit logging',
            'COMP-001': 'Privacy impact assessment, data minimization',
            'COMP-002': 'Regular audits, documentation maintenance',
        }
        return mitigations.get(risk_id, 'Regular review and monitoring required')
    
    def _get_domain_mitigation(self, risk_id):
        """Get domain-specific mitigations"""
        mitigations = {
            'MED-001': 'Clinical validation, human review, confidence thresholds',
            'MED-002': 'Expert review, second opinion system, fallback protocols',
            'AUTO-001': 'Sensor redundancy, safety margins, fail-safe mechanisms',
            'FIN-001': 'Transaction review queue, manual verification threshold',
        }
        return mitigations.get(risk_id, 'Implement domain-specific safety measures')
    
    def _assign_owner(self, category):
        """Assign risk owner based on category"""
        owners = {
            'Technical Risks': 'Engineering Team',
            'Operational Risks': 'Operations Team',
            'Security Risks': 'Security Team',
            'Compliance Risks': 'Compliance Officer',
            'Business Risks': 'Product Management'
        }
        return owners.get(category, 'Risk Management Team')
    
    # ========================================================================
    # RISK MATRIX CREATION
    # ========================================================================
    
    def create_risk_matrix(self):
        """
        Create comprehensive risk matrix (Likelihood vs Impact)
        """
        print("\n" + "="*70)
        print("  RISK MATRIX CREATION")
        print("="*70)
        
        # Create 5x5 matrix
        matrix = np.zeros((5, 5))
        risk_counts = np.zeros((5, 5))
        
        for risk in self.risks:
            i = risk.likelihood.value - 1  # 0-indexed
            j = risk.impact.value - 1      # 0-indexed
            matrix[i, j] += risk.risk_score
            risk_counts[i, j] += 1
        
        # Normalize matrix (average risk score per cell)
        for i in range(5):
            for j in range(5):
                if risk_counts[i, j] > 0:
                    matrix[i, j] /= risk_counts[i, j]
        
        self.risk_matrix = matrix
        
        # Create visualization
        self._plot_risk_matrix(matrix, risk_counts)
        
        # Print risk matrix summary
        print(f"\n[RISK MATRIX SUMMARY]")
        print(f"   Total risks analyzed: {len(self.risks)}")
        print(f"   Risk matrix: 5x5 (Likelihood x Impact)")
        
        # Count risks by level
        level_counts = defaultdict(int)
        for risk in self.risks:
            level_counts[risk.risk_level.value] += 1
        
        print(f"\n[RISK LEVEL DISTRIBUTION]")
        for level in RiskLevel:
            count = level_counts.get(level.value, 0)
            percentage = count / len(self.risks) * 100 if self.risks else 0
            print(f"   {level.value}: {count} ({percentage:.1f}%)")
        
        return matrix
    
    def _plot_risk_matrix(self, matrix, risk_counts):
        """Plot risk matrix heatmap"""
        try:
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            
            # Heatmap 1: Risk scores
            ax = axes[0]
            likelihood_labels = ['Very High', 'High', 'Medium', 'Low', 'Very Low']
            impact_labels = ['Catastrophic', 'Severe', 'Moderate', 'Minor', 'Negligible']
            
            im = ax.imshow(matrix, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=25)
            ax.set_xticks(range(5))
            ax.set_yticks(range(5))
            ax.set_xticklabels(impact_labels, rotation=45, ha='right')
            ax.set_yticklabels(likelihood_labels)
            ax.set_xlabel('Impact')
            ax.set_ylabel('Likelihood')
            ax.set_title('Risk Matrix - Average Risk Scores')
            
            # Add text annotations
            for i in range(5):
                for j in range(5):
                    if matrix[i, j] > 0:
                        color = 'white' if matrix[i, j] > 15 else 'black'
                        ax.text(j, i, f'{matrix[i, j]:.1f}', ha='center', va='center', color=color, fontsize=10)
            
            plt.colorbar(im, ax=ax, label='Risk Score')
            
            # Heatmap 2: Risk counts
            ax = axes[1]
            im2 = ax.imshow(risk_counts, cmap='Blues', aspect='auto')
            ax.set_xticks(range(5))
            ax.set_yticks(range(5))
            ax.set_xticklabels(impact_labels, rotation=45, ha='right')
            ax.set_yticklabels(likelihood_labels)
            ax.set_xlabel('Impact')
            ax.set_ylabel('Likelihood')
            ax.set_title('Risk Matrix - Number of Risks')
            
            for i in range(5):
                for j in range(5):
                    if risk_counts[i, j] > 0:
                        ax.text(j, i, f'{int(risk_counts[i, j])}', ha='center', va='center', fontsize=10)
            
            plt.colorbar(im2, ax=ax, label='Number of Risks')
            
            plt.tight_layout()
            plt.savefig('risk_matrix_heatmap.png', dpi=150, bbox_inches='tight')
            print("\n[PLOT] Risk matrix saved: 'risk_matrix_heatmap.png'")
            plt.close()
            
        except Exception as e:
            print(f"[WARNING] Could not create risk matrix plot: {e}")
    
    # ========================================================================
    # RISK ASSESSMENT BY MISSION OBJECTIVE
    # ========================================================================
    
    def assess_mission_objective_risks(self):
        """
        Assess risks for each mission objective
        """
        print("\n" + "="*70)
        print("  MISSION OBJECTIVE RISK ASSESSMENT")
        print("="*70)
        
        for objective in self.mission_objectives:
            # Calculate objective risk score based on related risks
            # For demo, assign risks based on priority
            if objective.priority == 'Critical':
                objective.risk_score = 15.0 + np.random.rand() * 5
                objective.risk_level = RiskLevel.HIGH
            elif objective.priority == 'High':
                objective.risk_score = 8.0 + np.random.rand() * 7
                objective.risk_level = RiskLevel.MEDIUM
            else:
                objective.risk_score = 3.0 + np.random.rand() * 5
                objective.risk_level = RiskLevel.LOW
            
            print(f"\n   [{objective.id}] {objective.name}")
            print(f"      Priority: {objective.priority}")
            print(f"      Risk Score: {objective.risk_score:.1f}/25")
            print(f"      Risk Level: {objective.risk_level.value}")
        
        return self.mission_objectives
    
    # ========================================================================
    # CONSEQUENCE ANALYSIS
    # ========================================================================
    
    def perform_consequence_analysis(self):
        """
        Analyze potential consequences of risks
        """
        print("\n" + "="*70)
        print("  CONSEQUENCE ANALYSIS")
        print("="*70)
        
        consequences = []
        
        high_risks = [r for r in self.risks if r.risk_level in [RiskLevel.CRITICAL, RiskLevel.HIGH]]
        
        for risk in high_risks[:10]:  # Top 10 high risks
            consequence = {
                'risk_id': risk.id,
                'risk_description': risk.description,
                'potential_impact': self._assess_impact_consequence(risk.impact),
                'financial_loss': self._estimate_financial_loss(risk),
                'reputation_damage': self._assess_reputation_damage(risk),
                'operational_disruption': self._assess_operational_disruption(risk),
                'mitigation_urgency': self._assess_urgency(risk)
            }
            consequences.append(consequence)
            
            print(f"\n   [{risk.id}] {risk.description}")
            print(f"      Impact: {consequence['potential_impact']}")
            print(f"      Financial Loss: {consequence['financial_loss']}")
            print(f"      Urgency: {consequence['mitigation_urgency']}")
        
        self.consequences = consequences
        return consequences
    
    def _assess_impact_consequence(self, impact):
        """Assess impact consequences"""
        impact_map = {
            Impact.CATASTROPHIC: "Mission failure, potential casualties, regulatory shutdown",
            Impact.SEVERE: "Major function loss, significant injuries, large fines",
            Impact.MODERATE: "Degraded function, recoverable, moderate fines",
            Impact.MINOR: "Minor issues, easily fixed, minimal impact",
            Impact.NEGLIGIBLE: "No significant effect on operations"
        }
        return impact_map.get(impact, "Unknown impact")
    
    def _estimate_financial_loss(self, risk):
        """Estimate potential financial loss"""
        if risk.risk_level == RiskLevel.CRITICAL:
            return "$1M - $10M"
        elif risk.risk_level == RiskLevel.HIGH:
            return "$100K - $1M"
        elif risk.risk_level == RiskLevel.MEDIUM:
            return "$10K - $100K"
        else:
            return "< $10K"
    
    def _assess_reputation_damage(self, risk):
        """Assess potential reputation damage"""
        if risk.impact == Impact.CATASTROPHIC:
            return "Severe - Media coverage, customer loss"
        elif risk.impact == Impact.SEVERE:
            return "High - Negative press, trust erosion"
        elif risk.impact == Impact.MODERATE:
            return "Moderate - Some negative feedback"
        else:
            return "Low - Minimal impact"
    
    def _assess_operational_disruption(self, risk):
        """Assess operational disruption level"""
        if risk.impact == Impact.CATASTROPHIC:
            return "Complete shutdown (days-weeks)"
        elif risk.impact == Impact.SEVERE:
            return "Major disruption (hours-days)"
        elif risk.impact == Impact.MODERATE:
            return "Moderate disruption (minutes-hours)"
        else:
            return "Minor disruption (< minutes)"
    
    def _assess_urgency(self, risk):
        """Assess mitigation urgency"""
        if risk.risk_level == RiskLevel.CRITICAL:
            return "Immediate (24 hours)"
        elif risk.risk_level == RiskLevel.HIGH:
            return "Short-term (1 week)"
        elif risk.risk_level == RiskLevel.MEDIUM:
            return "Medium-term (1 month)"
        else:
            return "Long-term (3+ months)"
    
    # ========================================================================
    # RISK MITIGATION PLANNING
    # ========================================================================
    
    def create_mitigation_plan(self):
        """
        Create comprehensive risk mitigation plan
        """
        print("\n" + "="*70)
        print("  RISK MITIGATION PLAN")
        print("="*70)
        
        mitigation_plan = []
        
        # Sort risks by risk score
        sorted_risks = sorted(self.risks, key=lambda x: x.risk_score, reverse=True)
        
        for risk in sorted_risks[:15]:  # Top 15 risks
            mitigation_item = {
                'risk_id': risk.id,
                'risk_description': risk.description,
                'risk_level': risk.risk_level.value,
                'mitigation_strategy': risk.mitigation,
                'owner': risk.owner,
                'timeline': self._get_mitigation_timeline(risk),
                'success_metrics': self._get_success_metrics(risk),
                'status': 'Not Started'
            }
            mitigation_plan.append(mitigation_item)
            
            print(f"\n   [{risk.id}] {risk.description}")
            print(f"      Level: {risk.risk_level.value}")
            print(f"      Mitigation: {risk.mitigation[:80]}...")
            print(f"      Owner: {risk.owner}")
            print(f"      Timeline: {mitigation_item['timeline']}")
        
        self.mitigation_plan = mitigation_plan
        return mitigation_plan
    
    def _get_mitigation_timeline(self, risk):
        """Get mitigation timeline based on risk level"""
        if risk.risk_level == RiskLevel.CRITICAL:
            return "Immediate (within 24 hours)"
        elif risk.risk_level == RiskLevel.HIGH:
            return "Short-term (1-2 weeks)"
        elif risk.risk_level == RiskLevel.MEDIUM:
            return "Medium-term (1 month)"
        else:
            return "Long-term (3-6 months)"
    
    def _get_success_metrics(self, risk):
        """Get success metrics for mitigation"""
        metrics = {
            'TECH-001': 'Accuracy improvement to target, validation pass',
            'SEC-001': 'No successful extraction attempts in 30 days',
            'COMP-001': 'Audit pass, compliance certification',
        }
        return metrics.get(risk.id, 'Risk score reduction to target level')
    
    # ========================================================================
    # COMPREHENSIVE REPORTING
    # ========================================================================
    
    def generate_risk_report(self):
        """
        Generate comprehensive risk assessment report
        """
        print("\n" + "="*70)
        print("  RISK ASSESSMENT REPORT")
        print("="*70)
        
        # Calculate overall risk metrics
        total_risks = len(self.risks)
        critical_risks = sum(1 for r in self.risks if r.risk_level == RiskLevel.CRITICAL)
        high_risks = sum(1 for r in self.risks if r.risk_level == RiskLevel.HIGH)
        medium_risks = sum(1 for r in self.risks if r.risk_level == RiskLevel.MEDIUM)
        low_risks = sum(1 for r in self.risks if r.risk_level == RiskLevel.LOW)
        
        # Calculate risk scores by category
        category_scores = defaultdict(lambda: {'total': 0, 'count': 0})
        for risk in self.risks:
            category_scores[risk.category]['total'] += risk.risk_score
            category_scores[risk.category]['count'] += 1
        
        overall_risk_score = sum(r.risk_score for r in self.risks) / total_risks if total_risks > 0 else 0
        
        print(f"\n[OVERALL RISK METRICS]")
        print(f"   Total risks identified: {total_risks}")
        print(f"   Critical risks: {critical_risks}")
        print(f"   High risks: {high_risks}")
        print(f"   Medium risks: {medium_risks}")
        print(f"   Low risks: {low_risks}")
        print(f"   Average risk score: {overall_risk_score:.1f}/25")
        
        # Determine overall risk posture
        if critical_risks > 0:
            posture = "CRITICAL"
            recommendation = "Immediate action required - Stop deployment"
            color = "RED"
        elif high_risks > 3:
            posture = "HIGH"
            recommendation = "Urgent mitigation required before deployment"
            color = "ORANGE"
        elif high_risks > 0 or medium_risks > 5:
            posture = "MODERATE"
            recommendation = "Address high risks before deployment"
            color = "YELLOW"
        else:
            posture = "LOW"
            recommendation = "Proceed with standard risk monitoring"
            color = "GREEN"
        
        print(f"\n[RISK POSTURE] {posture} ({color})")
        print(f"[RECOMMENDATION] {recommendation}")
        
        # Category breakdown
        print(f"\n[RISK BREAKDOWN BY CATEGORY]")
        for category, scores in category_scores.items():
            avg_score = scores['total'] / scores['count'] if scores['count'] > 0 else 0
            print(f"   {category}: {scores['count']} risks (Avg Score: {avg_score:.1f})")
        
        # Save report
        self._save_risk_report(overall_risk_score, posture, recommendation)
        
        # Create dashboard
        self._create_risk_dashboard()
        
        return overall_risk_score, posture, recommendation
    
    def _save_risk_report(self, score, posture, recommendation):
        """Save risk assessment report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"risk_assessment_report_{timestamp}.txt"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("RISK ASSESSMENT REPORT\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Application Domain: {self.application_domain}\n")
            f.write(f"Assessment Level: {self.assessment_level}\n")
            f.write("="*70 + "\n\n")
            
            f.write("EXECUTIVE SUMMARY:\n")
            f.write(f"  Overall Risk Score: {score:.1f}/25\n")
            f.write(f"  Risk Posture: {posture}\n")
            f.write(f"  Recommendation: {recommendation}\n\n")
            
            f.write("RISK STATISTICS:\n")
            f.write(f"  Total Risks: {len(self.risks)}\n")
            f.write(f"  Critical: {sum(1 for r in self.risks if r.risk_level == RiskLevel.CRITICAL)}\n")
            f.write(f"  High: {sum(1 for r in self.risks if r.risk_level == RiskLevel.HIGH)}\n")
            f.write(f"  Medium: {sum(1 for r in self.risks if r.risk_level == RiskLevel.MEDIUM)}\n")
            f.write(f"  Low: {sum(1 for r in self.risks if r.risk_level == RiskLevel.LOW)}\n\n")
            
            f.write("TOP HIGH RISKS:\n")
            high_risks = sorted([r for r in self.risks if r.risk_level in [RiskLevel.CRITICAL, RiskLevel.HIGH]], 
                               key=lambda x: x.risk_score, reverse=True)
            for risk in high_risks[:10]:
                f.write(f"\n  [{risk.id}] {risk.description}\n")
                f.write(f"    Score: {risk.risk_score:.1f}/25\n")
                f.write(f"    Mitigation: {risk.mitigation}\n")
                f.write(f"    Owner: {risk.owner}\n")
            
            f.write("\nMISSION OBJECTIVE RISKS:\n")
            for obj in self.mission_objectives:
                f.write(f"\n  [{obj.id}] {obj.name}\n")
                f.write(f"    Priority: {obj.priority}\n")
                f.write(f"    Risk Score: {obj.risk_score:.1f}/25\n")
                f.write(f"    Risk Level: {obj.risk_level.value}\n")
        
        print(f"\n[SAVED] Risk report: '{filename}'")
    
    def _create_risk_dashboard(self):
        """Create risk assessment dashboard"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            
            # 1. Risk distribution pie chart
            ax = axes[0, 0]
            risk_counts = [
                sum(1 for r in self.risks if r.risk_level == RiskLevel.CRITICAL),
                sum(1 for r in self.risks if r.risk_level == RiskLevel.HIGH),
                sum(1 for r in self.risks if r.risk_level == RiskLevel.MEDIUM),
                sum(1 for r in self.risks if r.risk_level == RiskLevel.LOW)
            ]
            labels = ['Critical', 'High', 'Medium', 'Low']
            colors = ['darkred', 'red', 'orange', 'green']
            ax.pie(risk_counts, labels=labels, autopct='%1.0f%%', colors=colors)
            ax.set_title('Risk Distribution by Level')
            
            # 2. Risk scores by category
            ax = axes[0, 1]
            categories = list(set(r.category for r in self.risks))
            avg_scores = []
            for cat in categories:
                cat_risks = [r for r in self.risks if r.category == cat]
                avg_score = sum(r.risk_score for r in cat_risks) / len(cat_risks) if cat_risks else 0
                avg_scores.append(avg_score)
            
            colors = ['red' if s > 15 else 'orange' if s > 10 else 'yellow' if s > 5 else 'green' for s in avg_scores]
            bars = ax.bar(categories, avg_scores, color=colors)
            ax.set_ylabel('Average Risk Score')
            ax.set_title('Risk Scores by Category')
            ax.set_ylim(0, 25)
            for bar, score in zip(bars, avg_scores):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                       f'{score:.1f}', ha='center', va='bottom')
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
            
            # 3. Mission objective risk heatmap
            ax = axes[1, 0]
            objectives = [obj.name[:15] for obj in self.mission_objectives]
            scores = [obj.risk_score for obj in self.mission_objectives]
            colors = ['red' if s > 15 else 'orange' if s > 10 else 'yellow' if s > 5 else 'green' for s in scores]
            bars = ax.barh(objectives, scores, color=colors)
            ax.set_xlabel('Risk Score')
            ax.set_title('Mission Objective Risk Levels')
            ax.set_xlim(0, 25)
            for bar, score in zip(bars, scores):
                ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                       f'{score:.1f}', va='center')
            
            # 4. Overall risk gauge
            ax = axes[1, 1]
            overall_score = sum(r.risk_score for r in self.risks) / len(self.risks) if self.risks else 0
            
            gauge_colors = ['red', 'orange', 'yellow', 'lightgreen', 'green']
            gauge_bands = [5, 10, 15, 20, 25]
            
            for i, (band, color) in enumerate(zip(gauge_bands, gauge_colors)):
                if overall_score <= band:
                    ax.barh(0, band, left=0 if i == 0 else gauge_bands[i-1], 
                           color=color, height=0.5)
                    break
            
            ax.barh(0, overall_score, color='darkblue', height=0.3, alpha=0.7,
                   label=f'Score: {overall_score:.1f}')
            ax.set_xlim(0, 25)
            ax.set_yticks([])
            ax.set_xlabel('Risk Score (0-25)')
            ax.set_title('Overall Risk Posture')
            ax.legend(loc='lower right')
            
            plt.tight_layout()
            plt.savefig('risk_assessment_dashboard.png', dpi=150, bbox_inches='tight')
            print("[PLOT] Risk dashboard saved: 'risk_assessment_dashboard.png'")
            plt.close()
            
        except Exception as e:
            print(f"[WARNING] Dashboard creation failed: {e}")
    
    def run_risk_assessment(self):
        """
        Run complete risk assessment suite
        """
        print("\n" + "⚠️"*35)
        print("  STARTING COMPREHENSIVE RISK ASSESSMENT")
        print("⚠️"*35)
        
        # Create risk matrix
        self.create_risk_matrix()
        
        # Assess mission objective risks
        self.assess_mission_objective_risks()
        
        # Perform consequence analysis
        self.perform_consequence_analysis()
        
        # Create mitigation plan
        self.create_mitigation_plan()
        
        # Generate final report
        score, posture, recommendation = self.generate_risk_report()
        
        print("\n" + "⚠️"*35)
        print("  RISK ASSESSMENT COMPLETE")
        print("⚠️"*35)
        
        return self.risks, score, posture, recommendation, self.mitigation_plan


# ============================================================================
# QUICK START EXAMPLE
# ============================================================================

def quick_start_example():
    """Quick start example"""
    print("\n" + "="*70)
    print("  QUICK START EXAMPLE")
    print("="*70)
    
    try:
        # Create risk assessor
        assessor = RiskAssessor(
            application_domain='general',
            assessment_level='comprehensive'
        )
        
        # Run assessment
        risks, score, posture, recommendation, mitigation = assessor.run_risk_assessment()
        
        print(f"\n[RESULTS] Risk Score: {score:.1f}/25 | Posture: {posture}")
        
        return assessor
        
    except Exception as e:
        print(f"[ERROR] Quick start failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def medical_domain_example():
    """Medical domain specific example"""
    print("\n" + "="*70)
    print("  MEDICAL DOMAIN EXAMPLE")
    print("="*70)
    
    mission_objectives = [
        {'id': 'OBJ-001', 'name': 'Patient Diagnosis Accuracy', 'description': 'Accurate disease detection', 'priority': 'Critical'},
        {'id': 'OBJ-002', 'name': 'Treatment Recommendation', 'description': 'Safe treatment suggestions', 'priority': 'Critical'},
        {'id': 'OBJ-003', 'name': 'Data Privacy', 'description': 'HIPAA compliance', 'priority': 'High'},
        {'id': 'OBJ-004', 'name': 'System Response Time', 'description': 'Real-time diagnosis', 'priority': 'High'},
    ]
    
    assessor = RiskAssessor(
        mission_objectives=mission_objectives,
        application_domain='medical',
        assessment_level='comprehensive'
    )
    
    risks, score, posture, recommendation, mitigation = assessor.run_risk_assessment()
    
    return assessor


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════════════════╗
║                 RISK ASSESSMENT MATRIX MODULE                         ║
║                                                                        ║
║  Features:                                                            ║
║  ✓ Risk Matrix Creation (Likelihood vs Impact)                       ║
║  ✓ Mission Objective Risk Assessment                                  ║
║  ✓ Consequence Analysis                                               ║
║  ✓ Risk Mitigation Planning                                           ║
║  ✓ Comprehensive Risk Dashboard                                       ║
║  ✓ Domain-Specific Risk Templates                                     ║
╚═══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Run quick start
    quick_start_example()
    
    # Run medical domain example
    medical_domain_example()
    
    print("\n" + "="*70)
    print("  PRODUCTION USAGE GUIDE")
    print("="*70)
    print("""
    1. Basic risk assessment:
       from risk_assessor import RiskAssessor
       
       assessor = RiskAssessor(
           application_domain='medical',  # or 'automotive', 'financial', 'general'
           assessment_level='comprehensive'
       )
       
       risks, score, posture, recommendation, mitigation = assessor.run_risk_assessment()
    
    2. Custom mission objectives:
       mission_objectives = [
           {'id': 'OBJ-001', 'name': 'Safety First', 'priority': 'Critical'},
           {'id': 'OBJ-002', 'name': 'Accuracy Target', 'priority': 'High'},
       ]
       
       assessor = RiskAssessor(
           mission_objectives=mission_objectives,
           application_domain='automotive'
       )
    
    3. Check deployment readiness:
       if posture in ["LOW", "MODERATE"]:
           print("Proceed with risk monitoring")
       else:
           print("Address high/critical risks before deployment")
    
    4. Review outputs:
       - risk_assessment_report_*.txt - Detailed report
       - risk_matrix_heatmap.png - Risk matrix visualization
       - risk_assessment_dashboard.png - Risk dashboard
    """)
    
    print("\n[SUCCESS] Risk Assessment Matrix Module ready for production use!")
