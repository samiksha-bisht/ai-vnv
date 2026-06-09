"""
================================================================================
HUMAN INTERVENTION MODULE - PRODUCTION READY
================================================================================
Purpose: Determine the level of human oversight required for AI systems

Classification Levels:
- FULL AUTOMATION: No human oversight, fully autonomous
- CONDITIONAL AUTOMATION: Human oversight for edge cases only
- HIGH AUTOMATION: Human approval for critical decisions
- PARTIAL AUTOMATION: Human-in-the-loop for all decisions
- MANUAL CONTROL: Human makes all decisions, AI assists only

Assessment Factors:
- Criticality Level (CL1-CL5)
- Risk Score (0-100)
- Safety Impact
- Regulatory Requirements
- Consequence Severity

Usage:
    oversight = HumanIntervention(criticality_level="CL4", risk_score=75)
    level, requirements = oversight.determine_oversight()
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

class HumanOversightLevel(Enum):
    """Human oversight levels"""
    FULL_AUTOMATION = "Full Automation"
    CONDITIONAL_AUTOMATION = "Conditional Automation"
    HIGH_AUTOMATION = "High Automation"
    PARTIAL_AUTOMATION = "Partial Automation"
    MANUAL_CONTROL = "Manual Control"
    
    def get_color(self):
        """Get color for visualization"""
        colors = {
            "Full Automation": "#00FF00",      # Green
            "Conditional Automation": "#90EE90", # Light Green
            "High Automation": "#FFD700",       # Gold
            "Partial Automation": "#FFA500",    # Orange
            "Manual Control": "#DC143C"         # Crimson Red
        }
        return colors.get(self.value, "#808080")
    
    def get_priority(self):
        """Get intervention priority"""
        priorities = {
            "Full Automation": "Level 0 - No human needed",
            "Conditional Automation": "Level 1 - Edge case review",
            "High Automation": "Level 2 - Critical approval",
            "Partial Automation": "Level 3 - Human-in-loop",
            "Manual Control": "Level 4 - Human decision"
        }
        return priorities.get(self.value, "Level 0")
    
    def get_response_time(self):
        """Get required human response time"""
        times = {
            "Full Automation": "N/A",
            "Conditional Automation": "< 5 minutes",
            "High Automation": "< 1 minute",
            "Partial Automation": "Real-time",
            "Manual Control": "Immediate"
        }
        return times.get(self.value, "N/A")

@dataclass
class OversightRequirement:
    """Human oversight requirements"""
    level: HumanOversightLevel
    required_actions: List[str]
    approval_threshold: float  # Confidence threshold for auto-decision
    review_frequency: str  # 'real-time', 'hourly', 'daily', 'weekly'
    escalation_procedure: str
    human_roles: List[str]
    training_requirements: List[str]
    monitoring_metrics: List[str]

@dataclass
class InterventionPoint:
    """Specific intervention points in the AI workflow"""
    point_id: str
    description: str
    trigger_condition: str
    action_required: str
    time_to_respond: str
    escalation_path: str

# ============================================================================
# OVERSIGHT FRAMEWORK
# ============================================================================

OVERSIGHT_MATRIX = {
    # (criticality_score_range, risk_level) -> oversight_level
    (0, 30): {
        'level': HumanOversightLevel.FULL_AUTOMATION,
        'threshold': 0.95,
        'review': 'weekly',
        'actions': ['Monitor logs', 'Periodic audit']
    },
    (30, 50): {
        'level': HumanOversightLevel.CONDITIONAL_AUTOMATION,
        'threshold': 0.90,
        'review': 'daily',
        'actions': ['Review edge cases', 'Weekly model review']
    },
    (50, 70): {
        'level': HumanOversightLevel.HIGH_AUTOMATION,
        'threshold': 0.85,
        'review': 'hourly',
        'actions': ['Approve critical decisions', 'Real-time monitoring']
    },
    (70, 85): {
        'level': HumanOversightLevel.PARTIAL_AUTOMATION,
        'threshold': 0.75,
        'review': 'realtime',
        'actions': ['Human-in-loop', 'Approve all decisions']
    },
    (85, 101): {
        'level': HumanOversightLevel.MANUAL_CONTROL,
        'threshold': 0.50,
        'review': 'realtime',
        'actions': ['Human makes decisions', 'AI only assists']
    }
}

# Domain-specific requirements
DOMAIN_REQUIREMENTS = {
    'medical': {
        'full_automation': False,  # Never allowed
        'minimum_oversight': HumanOversightLevel.PARTIAL_AUTOMATION,
        'required_roles': ['Medical Doctor', 'Clinical Specialist', 'Risk Manager'],
        'regulatory_compliance': ['FDA', 'HIPAA', 'MDR']
    },
    'automotive': {
        'full_automation': False,  # Driver must be able to take over
        'minimum_oversight': HumanOversightLevel.HIGH_AUTOMATION,
        'required_roles': ['Safety Engineer', 'Test Driver', 'Certification Body'],
        'regulatory_compliance': ['ISO 26262', 'UN R157']
    },
    'aerospace': {
        'full_automation': False,  # Never allowed
        'minimum_oversight': HumanOversightLevel.MANUAL_CONTROL,
        'required_roles': ['Pilot', 'Flight Engineer', 'Air Traffic Controller'],
        'regulatory_compliance': ['DO-178C', 'FAA', 'EASA']
    },
    'financial': {
        'full_automation': True,  # Allowed with limits
        'minimum_oversight': HumanOversightLevel.CONDITIONAL_AUTOMATION,
        'required_roles': ['Compliance Officer', 'Risk Analyst', 'Auditor'],
        'regulatory_compliance': ['SOX', 'PCI-DSS', 'Basel III']
    },
    'general': {
        'full_automation': True,
        'minimum_oversight': HumanOversightLevel.FULL_AUTOMATION,
        'required_roles': ['System Administrator', 'Quality Assurance'],
        'regulatory_compliance': ['GDPR', 'SOC2']
    }
}

# ============================================================================
# HUMAN INTERVENTION CLASS
# ============================================================================

class HumanIntervention:
    """
    Determines human oversight requirements for AI systems
    """
    
    def __init__(self, system_name: str = "AI System",
                 application_domain: str = 'general',
                 criticality_level: str = 'CL3',
                 risk_score: float = 50.0,
                 safety_impact: str = 'medium',
                 regulatory_requirements: List[str] = None,
                 deployment_environment: str = 'production'):
        """
        Initialize Human Intervention Assessor
        
        Parameters:
        -----------
        system_name : str
            Name of the AI system
        application_domain : str
            'medical', 'automotive', 'aerospace', 'financial', 'general'
        criticality_level : str
            'CL1', 'CL2', 'CL3', 'CL4', 'CL5'
        risk_score : float
            Risk score from 0-100
        safety_impact : str
            'none', 'low', 'medium', 'high', 'critical'
        regulatory_requirements : List[str]
            List of applicable regulations
        deployment_environment : str
            'development', 'staging', 'production', 'critical'
        """
        print("="*70)
        print("  HUMAN INTERVENTION MODULE - PRODUCTION READY")
        print("="*70)
        
        self.system_name = system_name
        self.application_domain = application_domain
        self.criticality_level = criticality_level
        self.risk_score = risk_score
        self.safety_impact = safety_impact
        self.regulatory_requirements = regulatory_requirements or []
        self.deployment_environment = deployment_environment
        
        # Get domain-specific settings
        self.domain_config = DOMAIN_REQUIREMENTS.get(application_domain, DOMAIN_REQUIREMENTS['general'])
        
        # Convert criticality level to numeric score
        self.criticality_numeric = self._criticality_to_numeric(criticality_level)
        
        # Calculate combined risk
        self.combined_risk = self._calculate_combined_risk()
        
        # Determine oversight level
        self.oversight_level = self._determine_oversight_level()
        
        # Generate requirements
        self.oversight_requirements = self._generate_oversight_requirements()
        
        # Generate intervention points
        self.intervention_points = self._generate_intervention_points()
        
        print(f"\n[INIT] Human Intervention Assessor ready")
        print(f"[SYSTEM] {system_name}")
        print(f"[DOMAIN] {application_domain.upper()}")
        print(f"[CRITICALITY] {criticality_level} (Score: {self.criticality_numeric:.0f})")
        print(f"[RISK SCORE] {risk_score:.1f}/100")
        print(f"[COMBINED RISK] {self.combined_risk:.1f}/100")
    
    def _criticality_to_numeric(self, level: str) -> float:
        """Convert CL level to numeric score"""
        mapping = {
            'CL1': 20,
            'CL2': 40,
            'CL3': 60,
            'CL4': 80,
            'CL5': 95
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
    
    def _calculate_combined_risk(self) -> float:
        """Calculate combined risk score"""
        # Weighted combination
        weights = {
            'criticality': 0.40,
            'risk_score': 0.35,
            'safety': 0.25
        }
        
        safety_score = self._safety_to_score(self.safety_impact)
        
        combined = (self.criticality_numeric * weights['criticality'] +
                   self.risk_score * weights['risk_score'] +
                   safety_score * weights['safety'])
        
        return min(100, combined)
    
    def _determine_oversight_level(self) -> HumanOversightLevel:
        """Determine required oversight level based on risk"""
        
        # Check domain minimum requirements first
        min_level = self.domain_config.get('minimum_oversight', HumanOversightLevel.FULL_AUTOMATION)
        
        # Determine level from combined risk
        for (low, high), config in OVERSIGHT_MATRIX.items():
            if low <= self.combined_risk < high:
                level = config['level']
                break
        else:
            level = HumanOversightLevel.MANUAL_CONTROL
        
        # Ensure minimum domain requirement is met
        if self._level_to_numeric(level) < self._level_to_numeric(min_level):
            level = min_level
        
        # Special case: Medical domain never allows full automation
        if self.application_domain == 'medical' and level == HumanOversightLevel.FULL_AUTOMATION:
            level = HumanOversightLevel.CONDITIONAL_AUTOMATION
        
        return level
    
    def _level_to_numeric(self, level: HumanOversightLevel) -> int:
        """Convert oversight level to numeric for comparison"""
        mapping = {
            HumanOversightLevel.FULL_AUTOMATION: 1,
            HumanOversightLevel.CONDITIONAL_AUTOMATION: 2,
            HumanOversightLevel.HIGH_AUTOMATION: 3,
            HumanOversightLevel.PARTIAL_AUTOMATION: 4,
            HumanOversightLevel.MANUAL_CONTROL: 5
        }
        return mapping.get(level, 3)
    
    def _generate_oversight_requirements(self) -> OversightRequirement:
        """Generate detailed oversight requirements"""
        
        # Base requirements based on level
        level_config = OVERSIGHT_MATRIX.get(
            (self._get_risk_range()[0], self._get_risk_range()[1]),
            OVERSIGHT_MATRIX[(85, 101)]
        )
        
        required_actions = self._get_required_actions()
        approval_threshold = self._get_approval_threshold()
        review_frequency = self._get_review_frequency()
        escalation_procedure = self._get_escalation_procedure()
        human_roles = self._get_human_roles()
        training_requirements = self._get_training_requirements()
        monitoring_metrics = self._get_monitoring_metrics()
        
        return OversightRequirement(
            level=self.oversight_level,
            required_actions=required_actions,
            approval_threshold=approval_threshold,
            review_frequency=review_frequency,
            escalation_procedure=escalation_procedure,
            human_roles=human_roles,
            training_requirements=training_requirements,
            monitoring_metrics=monitoring_metrics
        )
    
    def _get_risk_range(self) -> Tuple[int, int]:
        """Get the risk range for current combined risk"""
        for (low, high), config in OVERSIGHT_MATRIX.items():
            if low <= self.combined_risk < high:
                return (low, high)
        return (85, 101)
    
    def _get_required_actions(self) -> List[str]:
        """Get required human actions based on oversight level"""
        actions_map = {
            HumanOversightLevel.FULL_AUTOMATION: [
                "Monitor system logs daily",
                "Review performance metrics weekly",
                "Conduct quarterly audits"
            ],
            HumanOversightLevel.CONDITIONAL_AUTOMATION: [
                "Review all edge case predictions",
                "Approve model updates",
                "Monitor confidence scores below threshold"
            ],
            HumanOversightLevel.HIGH_AUTOMATION: [
                "Approve all high-risk decisions",
                "Review random sample of decisions (10%)",
                "Override capability for all outputs"
            ],
            HumanOversightLevel.PARTIAL_AUTOMATION: [
                "Review and approve all decisions",
                "Provide input for all predictions",
                "Final sign-off required"
            ],
            HumanOversightLevel.MANUAL_CONTROL: [
                "Human makes all final decisions",
                "AI provides recommendations only",
                "Human reviews all AI suggestions"
            ]
        }
        return actions_map.get(self.oversight_level, actions_map[HumanOversightLevel.MANUAL_CONTROL])
    
    def _get_approval_threshold(self) -> float:
        """Get confidence threshold for auto-approval"""
        thresholds = {
            HumanOversightLevel.FULL_AUTOMATION: 0.95,
            HumanOversightLevel.CONDITIONAL_AUTOMATION: 0.90,
            HumanOversightLevel.HIGH_AUTOMATION: 0.85,
            HumanOversightLevel.PARTIAL_AUTOMATION: 0.75,
            HumanOversightLevel.MANUAL_CONTROL: 0.50
        }
        return thresholds.get(self.oversight_level, 0.85)
    
    def _get_review_frequency(self) -> str:
        """Get required review frequency"""
        frequencies = {
            HumanOversightLevel.FULL_AUTOMATION: "weekly",
            HumanOversightLevel.CONDITIONAL_AUTOMATION: "daily",
            HumanOversightLevel.HIGH_AUTOMATION: "hourly",
            HumanOversightLevel.PARTIAL_AUTOMATION: "realtime",
            HumanOversightLevel.MANUAL_CONTROL: "realtime"
        }
        return frequencies.get(self.oversight_level, "daily")
    
    def _get_escalation_procedure(self) -> str:
        """Get escalation procedure for failures"""
        if self.oversight_level in [HumanOversightLevel.FULL_AUTOMATION, HumanOversightLevel.CONDITIONAL_AUTOMATION]:
            return "Automated alert to on-call engineer → Escalate to team lead if unresolved in 15 min"
        elif self.oversight_level == HumanOversightLevel.HIGH_AUTOMATION:
            return "Immediate alert to human operator → Escalate to supervisor if unresolved in 5 min"
        elif self.oversight_level == HumanOversightLevel.PARTIAL_AUTOMATION:
            return "Direct handoff to human operator → Supervisor review if human unavailable"
        else:
            return "Human operator always present → Management notified immediately"
    
    def _get_human_roles(self) -> List[str]:
        """Get required human roles"""
        base_roles = self.domain_config.get('required_roles', [])
        
        if self.oversight_level == HumanOversightLevel.FULL_AUTOMATION:
            return base_roles + ["System Monitor"]
        elif self.oversight_level == HumanOversightLevel.CONDITIONAL_AUTOMATION:
            return base_roles + ["Edge Case Reviewer", "Quality Assurance"]
        elif self.oversight_level == HumanOversightLevel.HIGH_AUTOMATION:
            return base_roles + ["Decision Approver", "Risk Manager"]
        elif self.oversight_level == HumanOversightLevel.PARTIAL_AUTOMATION:
            return base_roles + ["Human-in-the-loop Operator", "Supervisor"]
        else:
            return base_roles + ["Primary Decision Maker", "Backup Operator"]
    
    def _get_training_requirements(self) -> List[str]:
        """Get training requirements for human operators"""
        training = [
            "System functionality and limitations",
            "Oversight procedures and responsibilities",
            "Emergency response protocols"
        ]
        
        if self.oversight_level in [HumanOversightLevel.PARTIAL_AUTOMATION, HumanOversightLevel.MANUAL_CONTROL]:
            training.extend([
                "Manual override procedures",
                "Failure mode identification",
                "Escalation protocols"
            ])
        
        if self.application_domain == 'medical':
            training.extend([
                "Clinical workflow integration",
                "Medical device regulations",
                "Patient safety protocols"
            ])
        elif self.application_domain == 'automotive':
            training.extend([
                "Vehicle safety systems",
                "Take-over request handling",
                "Emergency braking procedures"
            ])
        
        return training
    
    def _get_monitoring_metrics(self) -> List[str]:
        """Get metrics for monitoring human oversight"""
        metrics = [
            "Human response time",
            "Override rate",
            "Confidence score distribution",
            "Edge case frequency"
        ]
        
        if self.oversight_level in [HumanOversightLevel.PARTIAL_AUTOMATION, HumanOversightLevel.MANUAL_CONTROL]:
            metrics.extend([
                "Human decision accuracy",
                "Task completion rate",
                "Operator workload"
            ])
        
        return metrics
    
    def _generate_intervention_points(self) -> List[InterventionPoint]:
        """Generate specific intervention points in workflow"""
        points = []
        
        # Input validation intervention
        if self.oversight_level in [HumanOversightLevel.PARTIAL_AUTOMATION, HumanOversightLevel.MANUAL_CONTROL]:
            points.append(InterventionPoint(
                point_id="INT-001",
                description="Input data validation",
                trigger_condition="Unusual or out-of-range input",
                action_required="Human reviews and approves input",
                time_to_respond="30 seconds",
                escalation_path="Senior operator review"
            ))
        
        # Prediction confidence intervention
        threshold = self._get_approval_threshold()
        points.append(InterventionPoint(
            point_id="INT-002",
            description=f"Low confidence predictions (<{threshold:.0%})",
            trigger_condition=f"Model confidence below {threshold:.0%}",
            action_required="Human reviews and overrides if needed",
            time_to_respond="10 seconds",
            escalation_path="Supervisor approval for critical cases"
        ))
        
        # Edge case intervention
        if self.oversight_level != HumanOversightLevel.FULL_AUTOMATION:
            points.append(InterventionPoint(
                point_id="INT-003",
                description="Edge case detection",
                trigger_condition="Input matches edge case pattern",
                action_required="Human review and decision",
                time_to_respond="60 seconds",
                escalation_path="Expert review"
            ))
        
        # Output validation intervention
        if self.oversight_level in [HumanOversightLevel.PARTIAL_AUTOMATION, HumanOversightLevel.MANUAL_CONTROL]:
            points.append(InterventionPoint(
                point_id="INT-004",
                description="Critical output approval",
                trigger_condition="Output affects safety or compliance",
                action_required="Human approves before execution",
                time_to_respond="15 seconds",
                escalation_path="Management approval"
            ))
        
        # System health intervention
        points.append(InterventionPoint(
            point_id="INT-005",
            description="System degradation",
            trigger_condition="Performance metric below threshold",
            action_required="Human investigates and intervenes",
            time_to_respond="5 minutes",
            escalation_path="Engineering team"
        ))
        
        return points
    
    # ========================================================================
    # REPORTING AND VISUALIZATION
    # ========================================================================
    
    def generate_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive human intervention report
        """
        print("\n" + "="*70)
        print("  HUMAN INTERVENTION ASSESSMENT REPORT")
        print("="*70)
        
        print(f"\n[SYSTEM INFORMATION]")
        print(f"   System Name: {self.system_name}")
        print(f"   Domain: {self.application_domain.upper()}")
        print(f"   Environment: {self.deployment_environment}")
        
        print(f"\n[RISK ASSESSMENT]")
        print(f"   Criticality Level: {self.criticality_level}")
        print(f"   Risk Score: {self.risk_score:.1f}/100")
        print(f"   Safety Impact: {self.safety_impact.upper()}")
        print(f"   Combined Risk: {self.combined_risk:.1f}/100")
        
        print(f"\n[OVERSIGHT DETERMINATION]")
        print(f"   Required Oversight: {self.oversight_level.value}")
        print(f"   Priority: {self.oversight_level.get_priority()}")
        print(f"   Response Time: {self.oversight_level.get_response_time()}")
        print(f"   Approval Threshold: {self.oversight_requirements.approval_threshold:.0%}")
        print(f"   Review Frequency: {self.oversight_requirements.review_frequency}")
        
        print(f"\n[REQUIRED ACTIONS]")
        for action in self.oversight_requirements.required_actions:
            print(f"   • {action}")
        
        print(f"\n[HUMAN ROLES REQUIRED]")
        for role in self.oversight_requirements.human_roles:
            print(f"   • {role}")
        
        print(f"\n[TRAINING REQUIREMENTS]")
        for training in self.oversight_requirements.training_requirements:
            print(f"   • {training}")
        
        print(f"\n[INTERVENTION POINTS]")
        for point in self.intervention_points:
            print(f"\n   [{point.point_id}] {point.description}")
            print(f"      Trigger: {point.trigger_condition}")
            print(f"      Action: {point.action_required}")
            print(f"      Response Time: {point.time_to_respond}")
        
        print(f"\n[ESCALATION PROCEDURE]")
        print(f"   {self.oversight_requirements.escalation_procedure}")
        
        print(f"\n[MONITORING METRICS]")
        for metric in self.oversight_requirements.monitoring_metrics:
            print(f"   • {metric}")
        
        # Deployment recommendation
        print(f"\n[DEPLOYMENT RECOMMENDATION]")
        if self.oversight_level == HumanOversightLevel.FULL_AUTOMATION:
            print("   ✅ Ready for fully autonomous deployment")
            print("   → Standard monitoring sufficient")
        elif self.oversight_level == HumanOversightLevel.CONDITIONAL_AUTOMATION:
            print("   ✅ Ready for conditional automation deployment")
            print("   → Implement edge case review workflow")
        elif self.oversight_level == HumanOversightLevel.HIGH_AUTOMATION:
            print("   ⚠️ Deploy with human approval for critical decisions")
            print("   → Establish real-time notification system")
        elif self.oversight_level == HumanOversightLevel.PARTIAL_AUTOMATION:
            print("   ❌ Deploy only with human-in-the-loop")
            print("   → Ensure operator availability 24/7")
        else:
            print("   ❌ DO NOT DEPLOY - Manual control required")
            print("   → AI can only assist, not decide")
        
        # Save report
        self._save_report()
        
        # Create dashboard
        self._create_dashboard()
        
        return {
            'oversight_level': self.oversight_level,
            'requirements': self.oversight_requirements,
            'intervention_points': self.intervention_points,
            'combined_risk': self.combined_risk
        }
    
    def _save_report(self):
        """Save human intervention report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"human_intervention_report_{self.system_name.replace(' ', '_')}_{timestamp}.txt"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("HUMAN INTERVENTION ASSESSMENT REPORT\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"System: {self.system_name}\n")
            f.write(f"Domain: {self.application_domain.upper()}\n")
            f.write("="*70 + "\n\n")
            
            f.write("OVERSIGHT DETERMINATION:\n")
            f.write(f"  Level: {self.oversight_level.value}\n")
            f.write(f"  Priority: {self.oversight_level.get_priority()}\n")
            f.write(f"  Response Time: {self.oversight_level.get_response_time()}\n\n")
            
            f.write("REQUIRED ACTIONS:\n")
            for action in self.oversight_requirements.required_actions:
                f.write(f"  • {action}\n")
            
            f.write("\nHUMAN ROLES:\n")
            for role in self.oversight_requirements.human_roles:
                f.write(f"  • {role}\n")
            
            f.write("\nTRAINING REQUIREMENTS:\n")
            for training in self.oversight_requirements.training_requirements:
                f.write(f"  • {training}\n")
            
            f.write("\nINTERVENTION POINTS:\n")
            for point in self.intervention_points:
                f.write(f"\n  [{point.point_id}] {point.description}\n")
                f.write(f"    Trigger: {point.trigger_condition}\n")
                f.write(f"    Action: {point.action_required}\n")
        
        print(f"\n[SAVED] Report: '{filename}'")
    
    def _create_dashboard(self):
        """Create human intervention dashboard"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            
            # 1. Oversight level gauge
            ax = axes[0, 0]
            level_order = ['Full Automation', 'Conditional Automation', 'High Automation', 
                          'Partial Automation', 'Manual Control']
            level_scores = [1, 2, 3, 4, 5]
            current_score = self._level_to_numeric(self.oversight_level)
            
            colors = ['green', 'lightgreen', 'gold', 'orange', 'red']
            for i, (level, score, color) in enumerate(zip(level_order, level_scores, colors)):
                if current_score >= score:
                    ax.barh(0, 1, left=score-1, color=color, height=0.5, alpha=0.7)
            
            ax.barh(0, 1, left=current_score-1, color='darkblue', height=0.3, alpha=0.8,
                   label=f'Current: {self.oversight_level.value}')
            ax.set_xlim(0, 5)
            ax.set_yticks([])
            ax.set_xticks([0.5, 1.5, 2.5, 3.5, 4.5])
            ax.set_xticklabels(level_order, rotation=45, ha='right')
            ax.set_title('Human Oversight Level')
            ax.legend(loc='lower right')
            
            # 2. Risk contribution pie chart
            ax = axes[0, 1]
            risk_components = {
                'Criticality': self.criticality_numeric * 0.4,
                'Risk Score': self.risk_score * 0.35,
                'Safety Impact': self._safety_to_score(self.safety_impact) * 0.25
            }
            labels = list(risk_components.keys())
            values = list(risk_components.values())
            colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
            ax.pie(values, labels=labels, autopct='%1.0f%%', colors=colors)
            ax.set_title('Risk Contribution Factors')
            
            # 3. Required actions and roles
            ax = axes[1, 0]
            actions = self.oversight_requirements.required_actions[:3]
            roles = self.oversight_requirements.human_roles[:3]
            y_pos = range(len(actions))
            ax.barh(y_pos, [100] * len(actions), color='lightblue', alpha=0.3)
            for i, (action, role) in enumerate(zip(actions, roles)):
                ax.text(5, i, f"Action: {action[:40]}", va='center', fontsize=9)
                ax.text(5, i - 0.25, f"Role: {role}", va='center', fontsize=8, color='gray')
            ax.set_xlim(0, 100)
            ax.set_yticks([])
            ax.set_title('Required Actions & Roles')
            ax.axis('off')
            
            # 4. Intervention points timeline
            ax = axes[1, 1]
            response_times = [int(p.time_to_respond.split()[0]) if p.time_to_respond.split()[0].isdigit() else 5 
                            for p in self.intervention_points]
            point_names = [p.point_id for p in self.intervention_points]
            colors = ['red' if t <= 1 else 'orange' if t <= 5 else 'green' for t in response_times]
            bars = ax.bar(point_names, response_times, color=colors)
            ax.set_ylabel('Response Time (seconds)')
            ax.set_title('Intervention Response Requirements')
            ax.axhline(y=10, color='orange', linestyle='--', label='Critical Threshold')
            ax.axhline(y=30, color='red', linestyle='--', label='Maximum Allowed')
            ax.legend()
            for bar, time in zip(bars, response_times):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                       f'{time}s', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig(f'human_intervention_dashboard_{self.system_name.replace(" ", "_")}.png', dpi=150, bbox_inches='tight')
            print(f"[PLOT] Dashboard saved: 'human_intervention_dashboard_{self.system_name.replace(' ', '_')}.png'")
            plt.close()
            
        except Exception as e:
            print(f"[WARNING] Dashboard creation failed: {e}")
    
    def determine_oversight(self) -> Tuple[HumanOversightLevel, OversightRequirement]:
        """
        Main method to determine human oversight requirements
        """
        print("\n" + "👤"*35)
        print("  DETERMINING HUMAN OVERSIGHT REQUIREMENTS")
        print("👤"*35)
        
        report = self.generate_report()
        
        print("\n" + "👤"*35)
        print("  ASSESSMENT COMPLETE")
        print("👤"*35)
        
        return self.oversight_level, self.oversight_requirements


# ============================================================================
# QUICK START EXAMPLES
# ============================================================================

def medical_domain_example():
    """Medical AI system example"""
    print("\n" + "="*70)
    print("  MEDICAL AI SYSTEM EXAMPLE")
    print("="*70)
    
    intervention = HumanIntervention(
        system_name="AI Diagnostic Assistant",
        application_domain='medical',
        criticality_level='CL5',  # Critical
        risk_score=85,
        safety_impact='critical',
        deployment_environment='production'
    )
    
    level, requirements = intervention.determine_oversight()
    
    return intervention


def automotive_domain_example():
    """Autonomous vehicle example"""
    print("\n" + "="*70)
    print("  AUTONOMOUS VEHICLE EXAMPLE")
    print("="*70)
    
    intervention = HumanIntervention(
        system_name="Autonomous Driving System",
        application_domain='automotive',
        criticality_level='CL4',  # High
        risk_score=75,
        safety_impact='high',
        deployment_environment='production'
    )
    
    level, requirements = intervention.determine_oversight()
    
    return intervention


def financial_domain_example():
    """Financial fraud detection example"""
    print("\n" + "="*70)
    print("  FINANCIAL SYSTEM EXAMPLE")
    print("="*70)
    
    intervention = HumanIntervention(
        system_name="Fraud Detection System",
        application_domain='financial',
        criticality_level='CL3',  # Moderate
        risk_score=60,
        safety_impact='low',
        deployment_environment='production'
    )
    
    level, requirements = intervention.determine_oversight()
    
    return intervention


def general_domain_example():
    """General business application example"""
    print("\n" + "="*70)
    print("  GENERAL BUSINESS EXAMPLE")
    print("="*70)
    
    intervention = HumanIntervention(
        system_name="Customer Recommendation Engine",
        application_domain='general',
        criticality_level='CL2',  # Low
        risk_score=30,
        safety_impact='none',
        deployment_environment='production'
    )
    
    level, requirements = intervention.determine_oversight()
    
    return intervention


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════════════════╗
║                    HUMAN INTERVENTION MODULE                          ║
║                                                                        ║
║  Determines human oversight requirements based on risk:               ║
║  👤 FULL AUTOMATION - No human oversight                             ║
║  👤 CONDITIONAL AUTOMATION - Edge cases only                          ║
║  👤 HIGH AUTOMATION - Critical decisions only                         ║
║  👤 PARTIAL AUTOMATION - Human-in-the-loop                            ║
║  👤 MANUAL CONTROL - Human makes all decisions                        ║
║                                                                        ║
║  Assessment Factors:                                                  ║
║  ✓ Criticality Level (CL1-CL5)                                       ║
║  ✓ Risk Score (0-100)                                                 ║
║  ✓ Safety Impact                                                      ║
║  ✓ Regulatory Requirements                                            ║
║  ✓ Domain-Specific Rules                                              ║
╚═══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Run examples
    medical_domain_example()
    print("\n" + "-"*70 + "\n")
    automotive_domain_example()
    print("\n" + "-"*70 + "\n")
    financial_domain_example()
    print("\n" + "-"*70 + "\n")
    general_domain_example()
    
    print("\n" + "="*70)
    print("  PRODUCTION USAGE GUIDE")
    print("="*70)
    print("""
    1. Basic oversight determination:
       from human_intervention import HumanIntervention
       
       intervention = HumanIntervention(
           system_name="Your AI System",
           application_domain='medical',  # or 'automotive', 'financial', 'general'
           criticality_level='CL4',       # CL1-CL5
           risk_score=75,                 # 0-100
           safety_impact='high'           # none, low, medium, high, critical
       )
       
       level, requirements = intervention.determine_oversight()
    
    2. Check deployment readiness:
       if level.value in ["Full Automation", "Conditional Automation"]:
           print("Ready for deployment with monitoring")
       elif level.value == "High Automation":
           print("Deploy with human approval for critical decisions")
       elif level.value == "Partial Automation":
           print("Requires human-in-the-loop - deploy with caution")
       else:
           print("Manual control required - DO NOT DEPLOY autonomously")
    
    3. Review outputs:
       - human_intervention_report_*.txt - Detailed report
       - human_intervention_dashboard_*.png - Visual dashboard
    """)
    
    print("\n[SUCCESS] Human Intervention Module ready for production use!")
