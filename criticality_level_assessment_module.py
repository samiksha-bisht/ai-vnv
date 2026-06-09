"""
================================================================================
CRITICALITY LEVEL ASSESSMENT MODULE - PRODUCTION READY
================================================================================
Purpose: Classify software based on risk levels using CL1 to CL5 classifications

Classification Levels:
- CL5 (Critical): Life-critical systems, failure causes catastrophic consequences
- CL4 (High): Safety-critical systems, failure causes severe injury/damage
- CL3 (Moderate): Mission-critical systems, failure causes major disruption
- CL2 (Low): Business-critical systems, failure causes moderate impact
- CL1 (Minimal): Low-risk systems, failure causes minor inconvenience

Assessment Factors:
- Safety Impact
- Financial Impact
- Operational Impact
- Regulatory Impact
- Reputation Impact
- Recovery Complexity

Usage:
    assessor = CriticalityAssessor(software_name="Medical Diagnosis AI")
    level, score = assessor.assess_criticality()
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

class CriticalityLevel(Enum):
    """Criticality classification levels"""
    CL5 = "CL5 - Critical"
    CL4 = "CL4 - High"
    CL3 = "CL3 - Moderate"
    CL2 = "CL2 - Low"
    CL1 = "CL1 - Minimal"
    
    def get_color(self):
        """Get color for visualization"""
        colors = {
            "CL5 - Critical": "#DC143C",  # Crimson Red
            "CL4 - High": "#FF6B6B",      # Light Red
            "CL3 - Moderate": "#FFA500",   # Orange
            "CL2 - Low": "#FFD700",        # Gold
            "CL1 - Minimal": "#90EE90"     # Light Green
        }
        return colors.get(self.value, "#808080")
    
    def get_action(self):
        """Get required action for level"""
        actions = {
            "CL5 - Critical": "Immediate mitigation, formal safety case, external audit",
            "CL4 - High": "Urgent mitigation, enhanced testing, management review",
            "CL3 - Moderate": "Planned mitigation, standard testing, regular review",
            "CL2 - Low": "Monitor, basic testing, periodic review",
            "CL1 - Minimal": "Accept, minimal testing, documentation only"
        }
        return actions.get(self.value, "Monitor as needed")

@dataclass
class AssessmentFactor:
    """Assessment factor data structure"""
    name: str
    weight: float
    score: float
    justification: str
    sub_factors: Dict[str, float] = field(default_factory=dict)

@dataclass
class CriticalityAssessment:
    """Complete criticality assessment result"""
    software_name: str
    overall_score: float
    criticality_level: CriticalityLevel
    factors: Dict[str, AssessmentFactor]
    recommendations: List[str]
    assessed_date: str = field(default_factory=lambda: datetime.now().isoformat())
    assessed_by: str = "AI V&V Agent"

# ============================================================================
# ASSESSMENT FRAMEWORK
# ============================================================================

ASSESSMENT_FACTORS = {
    'safety_impact': {
        'name': 'Safety Impact',
        'weight': 0.25,
        'description': 'Potential for physical harm, injury, or death',
        'levels': {
            1: 'No safety impact',
            2: 'Minor discomfort possible',
            3: 'Reversible injury possible',
            4: 'Serious injury possible',
            5: 'Death or permanent disability possible'
        }
    },
    'financial_impact': {
        'name': 'Financial Impact',
        'weight': 0.20,
        'description': 'Potential financial loss from failure',
        'levels': {
            1: '< $10K loss',
            2: '$10K - $100K loss',
            3: '$100K - $1M loss',
            4: '$1M - $10M loss',
            5: '> $10M loss'
        }
    },
    'operational_impact': {
        'name': 'Operational Impact',
        'weight': 0.15,
        'description': 'Impact on business operations',
        'levels': {
            1: 'No operational disruption',
            2: 'Minor disruption (< 1 hour)',
            3: 'Moderate disruption (1-8 hours)',
            4: 'Major disruption (1-7 days)',
            5: 'Complete shutdown (> 7 days)'
        }
    },
    'regulatory_impact': {
        'name': 'Regulatory Impact',
        'weight': 0.15,
        'description': 'Regulatory compliance risk',
        'levels': {
            1: 'No regulatory requirements',
            2: 'Minor reporting required',
            3: 'Moderate compliance burden',
            4: 'Major compliance requirements',
            5: 'Heavy regulation, certification required'
        }
    },
    'reputation_impact': {
        'name': 'Reputation Impact',
        'weight': 0.10,
        'description': 'Impact on brand and reputation',
        'levels': {
            1: 'No reputational impact',
            2: 'Minor local negative attention',
            3: 'Moderate industry attention',
            4: 'Major media coverage',
            5: 'Global scandal, brand damage'
        }
    },
    'recovery_complexity': {
        'name': 'Recovery Complexity',
        'weight': 0.15,
        'description': 'Difficulty of recovery from failure',
        'levels': {
            1: 'Immediate automatic recovery',
            2: 'Simple manual recovery (< 1 hour)',
            3: 'Moderate recovery effort (1 day)',
            4: 'Complex recovery (1 week)',
            5: 'Extremely difficult recovery (> 1 month)'
        }
    }
}

# ============================================================================
# INDUSTRY-SPECIFIC CRITERIA
# ============================================================================

INDUSTRY_CRITERIA = {
    'medical': {
        'safety_impact_weight': 0.35,
        'regulatory_impact_weight': 0.25,
        'description': 'Medical devices, diagnostic systems, treatment planning',
        'typical_level': 'CL4',
        'key_concerns': ['Patient safety', 'FDA approval', 'HIPAA compliance']
    },
    'automotive': {
        'safety_impact_weight': 0.40,
        'operational_impact_weight': 0.20,
        'description': 'Autonomous driving, ADAS, vehicle control',
        'typical_level': 'CL4',
        'key_concerns': ['Vehicle safety', 'ISO 26262', 'Real-time performance']
    },
    'aerospace': {
        'safety_impact_weight': 0.45,
        'recovery_complexity_weight': 0.20,
        'description': 'Flight control, navigation, avionics',
        'typical_level': 'CL5',
        'key_concerns': ['Passenger safety', 'DO-178C', 'Redundancy']
    },
    'financial': {
        'financial_impact_weight': 0.35,
        'regulatory_impact_weight': 0.25,
        'description': 'Trading systems, fraud detection, banking',
        'typical_level': 'CL3',
        'key_concerns': ['Financial loss', 'Compliance', 'Data security']
    },
    'general': {
        'description': 'General business applications, internal tools',
        'typical_level': 'CL2',
        'key_concerns': ['Business continuity', 'Data integrity']
    }
}

# ============================================================================
# CRITICALITY ASSESSOR CLASS
# ============================================================================

class CriticalityAssessor:
    """
    Comprehensive criticality level assessment for software systems
    """
    
    def __init__(self, software_name: str, software_description: str = "",
                 industry: str = 'general', assessment_depth: str = 'comprehensive',
                 custom_factors: Dict = None):
        """
        Initialize Criticality Assessor
        
        Parameters:
        -----------
        software_name : str
            Name of the software/system being assessed
        software_description : str
            Description of the software functionality
        industry : str
            'medical', 'automotive', 'aerospace', 'financial', 'general'
        assessment_depth : str
            'quick', 'standard', 'comprehensive'
        custom_factors : Dict
            Custom assessment factors and weights
        """
        print("="*70)
        print("  CRITICALITY LEVEL ASSESSMENT MODULE - PRODUCTION READY")
        print("="*70)
        
        self.software_name = software_name
        self.software_description = software_description
        self.industry = industry
        self.assessment_depth = assessment_depth
        
        # Get industry-specific settings
        self.industry_criteria = INDUSTRY_CRITERIA.get(industry, INDUSTRY_CRITERIA['general'])
        
        # Initialize assessment factors with industry weights
        self.assessment_factors = self._initialize_factors(custom_factors)
        
        # Assessment results
        self.assessment = None
        self.scores = {}
        self.recommendations = []
        
        print(f"\n[INIT] Criticality Assessor ready")
        print(f"[SOFTWARE] {software_name}")
        print(f"[INDUSTRY] {industry.upper()}")
        print(f"[DEPTH] {assessment_depth}")
        print(f"[TYPICAL LEVEL] {self.industry_criteria.get('typical_level', 'CL2')}")
    
    def _initialize_factors(self, custom_factors):
        """Initialize assessment factors with appropriate weights"""
        factors = {}
        
        # Get base weights from industry criteria
        weights = {
            'safety_impact': self.industry_criteria.get('safety_impact_weight', 0.25),
            'financial_impact': self.industry_criteria.get('financial_impact_weight', 0.20),
            'operational_impact': self.industry_criteria.get('operational_impact_weight', 0.15),
            'regulatory_impact': self.industry_criteria.get('regulatory_impact_weight', 0.15),
            'reputation_impact': self.industry_criteria.get('reputation_impact_weight', 0.10),
            'recovery_complexity': self.industry_criteria.get('recovery_complexity_weight', 0.15)
        }
        
        # Normalize weights to sum to 1.0
        total = sum(weights.values())
        for key in weights:
            weights[key] = weights[key] / total
        
        for factor_key, factor_info in ASSESSMENT_FACTORS.items():
            factors[factor_key] = AssessmentFactor(
                name=factor_info['name'],
                weight=weights.get(factor_key, factor_info['weight']),
                score=0,
                justification="",
                sub_factors={}
            )
        
        # Apply custom factors if provided
        if custom_factors:
            for key, custom_factor in custom_factors.items():
                if key in factors:
                    factors[key].weight = custom_factor.get('weight', factors[key].weight)
        
        return factors
    
    # ========================================================================
    # ASSESSMENT METHODS
    # ========================================================================
    
    def assess_safety_impact(self, answer_questions: bool = True):
        """
        Assess safety impact of the software
        
        Parameters:
        -----------
        answer_questions : bool
            If True, prompts for answers; if False, uses defaults
        """
        print("\n" + "="*70)
        print("  ASSESSMENT: SAFETY IMPACT")
        print("="*70)
        
        questions = [
            "Does the software control physical equipment?",
            "Can software failure cause injury?",
            "Is there potential for life-critical decisions?",
            "Are there safety certifications required?",
            "Does the software have fail-safe mechanisms?"
        ]
        
        scores = []
        
        if answer_questions:
            print("\nAnswer the following questions (1-5 scale):")
            print("1 = No impact, 5 = Severe impact\n")
            
            for q in questions:
                while True:
                    try:
                        response = input(f"  {q}\n    Score (1-5): ")
                        score = int(response)
                        if 1 <= score <= 5:
                            scores.append(score)
                            break
                        else:
                            print("  Please enter a number between 1 and 5")
                    except ValueError:
                        print("  Please enter a valid number")
        else:
            # Use default scores based on industry
            if self.industry == 'medical':
                scores = [5, 5, 4, 5, 4]
            elif self.industry == 'automotive':
                scores = [5, 5, 4, 5, 4]
            elif self.industry == 'aerospace':
                scores = [5, 5, 5, 5, 5]
            elif self.industry == 'financial':
                scores = [2, 2, 3, 3, 3]
            else:
                scores = [2, 2, 2, 2, 2]
        
        avg_score = np.mean(scores)
        self.assessment_factors['safety_impact'].score = avg_score
        self.assessment_factors['safety_impact'].justification = f"Average score of {avg_score:.1f}/5 across {len(questions)} safety criteria"
        
        print(f"\n[SAFETY IMPACT SCORE] {avg_score:.1f}/5")
        print(f"   Level: {self._get_factor_level(avg_score)}")
        
        return avg_score
    
    def _get_factor_level(self, score):
        """Get factor level description"""
        if score >= 4.5:
            return "Critical"
        elif score >= 3.5:
            return "High"
        elif score >= 2.5:
            return "Moderate"
        elif score >= 1.5:
            return "Low"
        else:
            return "Minimal"
    
    def assess_financial_impact(self, answer_questions: bool = True):
        """
        Assess financial impact of the software
        """
        print("\n" + "="*70)
        print("  ASSESSMENT: FINANCIAL IMPACT")
        print("="*70)
        
        questions = [
            "What is the potential revenue loss per hour of downtime?",
            "What is the cost of recovery from failure?",
            "Are there potential regulatory fines?",
            "What is the liability exposure?",
            "What is the cost of data loss?"
        ]
        
        scores = []
        
        if answer_questions and self.assessment_depth != 'quick':
            print("\nAnswer the following questions (1-5 scale):")
            print("1 = <$10K, 2 = $10K-100K, 3 = $100K-1M, 4 = $1M-10M, 5 = >$10M\n")
            
            for q in questions:
                while True:
                    try:
                        response = input(f"  {q}\n    Score (1-5): ")
                        score = int(response)
                        if 1 <= score <= 5:
                            scores.append(score)
                            break
                        else:
                            print("  Please enter a number between 1 and 5")
                    except ValueError:
                        print("  Please enter a valid number")
        else:
            # Use default scores based on industry
            if self.industry == 'medical':
                scores = [4, 4, 5, 5, 4]
            elif self.industry == 'automotive':
                scores = [4, 4, 4, 5, 3]
            elif self.industry == 'aerospace':
                scores = [5, 5, 5, 5, 5]
            elif self.industry == 'financial':
                scores = [5, 4, 5, 4, 5]
            else:
                scores = [3, 2, 2, 2, 2]
        
        avg_score = np.mean(scores)
        self.assessment_factors['financial_impact'].score = avg_score
        self.assessment_factors['financial_impact'].justification = f"Average score of {avg_score:.1f}/5 across financial criteria"
        
        print(f"\n[FINANCIAL IMPACT SCORE] {avg_score:.1f}/5")
        print(f"   Level: {self._get_factor_level(avg_score)}")
        
        return avg_score
    
    def assess_operational_impact(self, answer_questions: bool = True):
        """
        Assess operational impact of the software
        """
        print("\n" + "="*70)
        print("  ASSESSMENT: OPERATIONAL IMPACT")
        print("="*70)
        
        questions = [
            "How many users depend on this software?",
            "How critical is this software to daily operations?",
            "What is the acceptable downtime?",
            "Are there manual workarounds available?",
            "How many downstream systems depend on this?"
        ]
        
        scores = []
        
        if answer_questions and self.assessment_depth != 'quick':
            print("\nAnswer the following questions (1-5 scale):")
            print("1 = Minimal, 5 = Severe\n")
            
            for q in questions:
                while True:
                    try:
                        response = input(f"  {q}\n    Score (1-5): ")
                        score = int(response)
                        if 1 <= score <= 5:
                            scores.append(score)
                            break
                        else:
                            print("  Please enter a number between 1 and 5")
                    except ValueError:
                        print("  Please enter a valid number")
        else:
            # Default scores
            if self.industry in ['medical', 'aerospace']:
                scores = [5, 5, 4, 3, 5]
            elif self.industry == 'automotive':
                scores = [4, 5, 4, 3, 4]
            elif self.industry == 'financial':
                scores = [5, 5, 3, 3, 5]
            else:
                scores = [3, 3, 3, 4, 3]
        
        avg_score = np.mean(scores)
        self.assessment_factors['operational_impact'].score = avg_score
        self.assessment_factors['operational_impact'].justification = f"Average score of {avg_score:.1f}/5 across operational criteria"
        
        print(f"\n[OPERATIONAL IMPACT SCORE] {avg_score:.1f}/5")
        print(f"   Level: {self._get_factor_level(avg_score)}")
        
        return avg_score
    
    def assess_regulatory_impact(self, answer_questions: bool = True):
        """
        Assess regulatory impact of the software
        """
        print("\n" + "="*70)
        print("  ASSESSMENT: REGULATORY IMPACT")
        print("="*70)
        
        questions = [
            "What regulations apply to this software?",
            "Is certification required?",
            "What are the compliance audit requirements?",
            "What are the consequences of non-compliance?",
            "How complex is the regulatory landscape?"
        ]
        
        scores = []
        
        if answer_questions and self.assessment_depth != 'quick':
            print("\nAnswer the following questions (1-5 scale):")
            print("1 = None, 5 = Heavy regulation\n")
            
            for q in questions:
                while True:
                    try:
                        response = input(f"  {q}\n    Score (1-5): ")
                        score = int(response)
                        if 1 <= score <= 5:
                            scores.append(score)
                            break
                        else:
                            print("  Please enter a number between 1 and 5")
                    except ValueError:
                        print("  Please enter a valid number")
        else:
            # Default scores based on industry
            if self.industry == 'medical':
                scores = [5, 5, 5, 5, 5]
            elif self.industry == 'aerospace':
                scores = [5, 5, 5, 5, 5]
            elif self.industry == 'automotive':
                scores = [4, 4, 4, 4, 4]
            elif self.industry == 'financial':
                scores = [5, 3, 5, 5, 4]
            else:
                scores = [2, 1, 2, 2, 2]
        
        avg_score = np.mean(scores)
        self.assessment_factors['regulatory_impact'].score = avg_score
        self.assessment_factors['regulatory_impact'].justification = f"Average score of {avg_score:.1f}/5 across regulatory criteria"
        
        print(f"\n[REGULATORY IMPACT SCORE] {avg_score:.1f}/5")
        print(f"   Level: {self._get_factor_level(avg_score)}")
        
        return avg_score
    
    def assess_reputation_impact(self, answer_questions: bool = True):
        """
        Assess reputation impact of the software
        """
        print("\n" + "="*70)
        print("  ASSESSMENT: REPUTATION IMPACT")
        print("="*70)
        
        questions = [
            "How visible is this software to customers?",
            "What is the brand impact of failure?",
            "How competitive is this market?",
            "What is the media attention potential?",
            "What is the customer trust impact?"
        ]
        
        scores = []
        
        if answer_questions and self.assessment_depth != 'quick':
            print("\nAnswer the following questions (1-5 scale):")
            print("1 = Minimal, 5 = Severe\n")
            
            for q in questions:
                while True:
                    try:
                        response = input(f"  {q}\n    Score (1-5): ")
                        score = int(response)
                        if 1 <= score <= 5:
                            scores.append(score)
                            break
                        else:
                            print("  Please enter a number between 1 and 5")
                    except ValueError:
                        print("  Please enter a valid number")
        else:
            # Default scores
            if self.industry in ['medical', 'aerospace']:
                scores = [5, 5, 4, 5, 5]
            elif self.industry == 'automotive':
                scores = [4, 5, 4, 4, 4]
            elif self.industry == 'financial':
                scores = [4, 4, 5, 4, 5]
            else:
                scores = [3, 3, 2, 2, 3]
        
        avg_score = np.mean(scores)
        self.assessment_factors['reputation_impact'].score = avg_score
        self.assessment_factors['reputation_impact'].justification = f"Average score of {avg_score:.1f}/5 across reputation criteria"
        
        print(f"\n[REPUTATION IMPACT SCORE] {avg_score:.1f}/5")
        print(f"   Level: {self._get_factor_level(avg_score)}")
        
        return avg_score
    
    def assess_recovery_complexity(self, answer_questions: bool = True):
        """
        Assess recovery complexity of the software
        """
        print("\n" + "="*70)
        print("  ASSESSMENT: RECOVERY COMPLEXITY")
        print("="*70)
        
        questions = [
            "How complex is the system architecture?",
            "What is the Mean Time To Recovery (MTTR)?",
            "Are there backup systems available?",
            "How skilled are the recovery teams?",
            "How well-documented is the recovery process?"
        ]
        
        scores = []
        
        if answer_questions and self.assessment_depth != 'quick':
            print("\nAnswer the following questions (1-5 scale):")
            print("1 = Simple, 5 = Extremely complex\n")
            
            for q in questions:
                while True:
                    try:
                        response = input(f"  {q}\n    Score (1-5): ")
                        score = int(response)
                        if 1 <= score <= 5:
                            scores.append(score)
                            break
                        else:
                            print("  Please enter a number between 1 and 5")
                    except ValueError:
                        print("  Please enter a valid number")
        else:
            # Default scores
            if self.industry == 'aerospace':
                scores = [5, 5, 4, 5, 5]
            elif self.industry == 'medical':
                scores = [4, 4, 4, 4, 5]
            elif self.industry == 'automotive':
                scores = [4, 4, 3, 4, 4]
            elif self.industry == 'financial':
                scores = [4, 3, 4, 4, 4]
            else:
                scores = [3, 3, 3, 3, 3]
        
        avg_score = np.mean(scores)
        self.assessment_factors['recovery_complexity'].score = avg_score
        self.assessment_factors['recovery_complexity'].justification = f"Average score of {avg_score:.1f}/5 across recovery criteria"
        
        print(f"\n[RECOVERY COMPLEXITY SCORE] {avg_score:.1f}/5")
        print(f"   Level: {self._get_factor_level(avg_score)}")
        
        return avg_score
    
    # ========================================================================
    # CALCULATION AND CLASSIFICATION
    # ========================================================================
    
    def calculate_criticality_score(self):
        """
        Calculate overall criticality score
        """
        print("\n" + "="*70)
        print("  CRITICALITY SCORE CALCULATION")
        print("="*70)
        
        total_score = 0
        weighted_scores = {}
        
        for factor_key, factor in self.assessment_factors.items():
            weighted_score = factor.score * factor.weight
            weighted_scores[factor_key] = weighted_score
            total_score += weighted_score
            
            print(f"\n   {factor.name}:")
            print(f"      Score: {factor.score:.1f}/5")
            print(f"      Weight: {factor.weight:.0%}")
            print(f"      Weighted: {weighted_score:.2f}")
        
        # Normalize to 0-100 scale (original max is 5)
        overall_score = (total_score / 5) * 100
        
        # Determine criticality level
        if overall_score >= 85:
            level = CriticalityLevel.CL5
        elif overall_score >= 70:
            level = CriticalityLevel.CL4
        elif overall_score >= 50:
            level = CriticalityLevel.CL3
        elif overall_score >= 30:
            level = CriticalityLevel.CL2
        else:
            level = CriticalityLevel.CL1
        
        print(f"\n[OVERALL CRITICALITY SCORE] {overall_score:.1f}/100")
        print(f"[CRITICALITY LEVEL] {level.value}")
        print(f"[REQUIRED ACTION] {level.get_action()}")
        
        self.overall_score = overall_score
        self.criticality_level = level
        self.weighted_scores = weighted_scores
        
        return overall_score, level
    
    # ========================================================================
    # RECOMMENDATIONS GENERATION
    # ========================================================================
    
    def generate_recommendations(self):
        """
        Generate recommendations based on criticality level
        """
        print("\n" + "="*70)
        print("  CRITICALITY-BASED RECOMMENDATIONS")
        print("="*70)
        
        recommendations = []
        
        # Level-based recommendations
        if self.criticality_level == CriticalityLevel.CL5:
            recommendations.extend([
                "Implement formal safety case documentation",
                "Conduct independent third-party audit",
                "Implement full redundancy and fail-safe mechanisms",
                "Establish 24/7 monitoring and incident response",
                "Obtain required regulatory certifications"
            ])
        elif self.criticality_level == CriticalityLevel.CL4:
            recommendations.extend([
                "Conduct comprehensive risk assessment",
                "Implement enhanced testing (HIL, SIL)",
                "Establish formal change management process",
                "Implement automated monitoring and alerting",
                "Create detailed disaster recovery plan"
            ])
        elif self.criticality_level == CriticalityLevel.CL3:
            recommendations.extend([
                "Implement standard testing practices",
                "Establish regular review cycles",
                "Implement basic monitoring",
                "Create recovery procedures",
                "Document all critical paths"
            ])
        elif self.criticality_level == CriticalityLevel.CL2:
            recommendations.extend([
                "Maintain basic testing coverage",
                "Implement periodic reviews",
                "Document known issues",
                "Establish basic monitoring"
            ])
        else:
            recommendations.extend([
                "Document functionality",
                "Maintain basic issue tracking",
                "Review as needed"
            ])
        
        # Factor-specific recommendations
        for factor_key, factor in self.assessment_factors.items():
            if factor.score >= 4.0:
                if factor_key == 'safety_impact':
                    recommendations.append(f"HIGH SAFETY RISK: {factor.justification}")
                elif factor_key == 'financial_impact':
                    recommendations.append(f"HIGH FINANCIAL RISK: {factor.justification}")
                elif factor_key == 'regulatory_impact':
                    recommendations.append(f"HIGH REGULATORY RISK: {factor.justification}")
        
        # Industry-specific recommendations
        industry_recs = {
            'medical': [
                "Ensure FDA/CE marking compliance",
                "Implement clinical validation protocols",
                "Establish medical advisory board"
            ],
            'automotive': [
                "Ensure ISO 26262 compliance",
                "Implement functional safety processes",
                "Conduct HARA (Hazard Analysis)"
            ],
            'aerospace': [
                "Ensure DO-178C compliance",
                "Implement formal verification",
                "Establish safety review board"
            ],
            'financial': [
                "Ensure SOX/PCI compliance",
                "Implement fraud detection",
                "Establish audit trails"
            ]
        }
        
        if self.industry in industry_recs:
            recommendations.extend(industry_recs[self.industry])
        
        self.recommendations = list(dict.fromkeys(recommendations))  # Remove duplicates
        
        print(f"\n[RECOMMENDATIONS SUMMARY]")
        print(f"   Total recommendations: {len(self.recommendations)}")
        
        for i, rec in enumerate(self.recommendations[:10], 1):
            print(f"   {i}. {rec}")
        
        return recommendations
    
    # ========================================================================
    # COMPREHENSIVE REPORTING
    # ========================================================================
    
    def generate_report(self):
        """
        Generate comprehensive criticality assessment report
        """
        print("\n" + "="*70)
        print("  CRITICALITY ASSESSMENT REPORT")
        print("="*70)
        
        print(f"\n[SOFTWARE INFORMATION]")
        print(f"   Name: {self.software_name}")
        print(f"   Description: {self.software_description or 'Not provided'}")
        print(f"   Industry: {self.industry.upper()}")
        print(f"   Assessment Depth: {self.assessment_depth}")
        
        print(f"\n[ASSESSMENT RESULTS]")
        print(f"   Overall Score: {self.overall_score:.1f}/100")
        print(f"   Criticality Level: {self.criticality_level.value}")
        print(f"   Required Action: {self.criticality_level.get_action()}")
        
        print(f"\n[FACTOR BREAKDOWN]")
        for factor_key, factor in self.assessment_factors.items():
            weighted = self.weighted_scores.get(factor_key, 0)
            print(f"   {factor.name}:")
            print(f"      Score: {factor.score:.1f}/5 (Weight: {factor.weight:.0%}) → {weighted:.2f}")
        
        print(f"\n[RECOMMENDATIONS]")
        for rec in self.recommendations[:8]:
            print(f"   • {rec}")
        
        # Save report
        self._save_report()
        
        # Create dashboard
        self._create_dashboard()
        
        return self.overall_score, self.criticality_level
    
    def _save_report(self):
        """Save assessment report to file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"criticality_assessment_{self.software_name.replace(' ', '_')}_{timestamp}.txt"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("CRITICALITY LEVEL ASSESSMENT REPORT\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Software: {self.software_name}\n")
            f.write(f"Industry: {self.industry.upper()}\n")
            f.write("="*70 + "\n\n")
            
            f.write("EXECUTIVE SUMMARY:\n")
            f.write(f"  Criticality Score: {self.overall_score:.1f}/100\n")
            f.write(f"  Criticality Level: {self.criticality_level.value}\n")
            f.write(f"  Required Action: {self.criticality_level.get_action()}\n\n")
            
            f.write("DETAILED ASSESSMENT:\n")
            for factor_key, factor in self.assessment_factors.items():
                f.write(f"\n  {factor.name}:\n")
                f.write(f"    Score: {factor.score:.1f}/5\n")
                f.write(f"    Weight: {factor.weight:.0%}\n")
                f.write(f"    Justification: {factor.justification}\n")
            
            f.write("\nRECOMMENDATIONS:\n")
            for rec in self.recommendations:
                f.write(f"  • {rec}\n")
        
        print(f"\n[SAVED] Report: '{filename}'")
    
    def _create_dashboard(self):
        """Create visualization dashboard"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            
            # 1. Factor scores bar chart
            ax = axes[0, 0]
            factors = [f.name for f in self.assessment_factors.values()]
            scores = [f.score for f in self.assessment_factors.values()]
            colors = ['red' if s >= 4 else 'orange' if s >= 3 else 'yellow' if s >= 2 else 'green' for s in scores]
            bars = ax.bar(factors, scores, color=colors)
            ax.set_ylabel('Score (1-5)')
            ax.set_title('Criticality Factor Scores')
            ax.set_ylim(0, 5.5)
            for bar, score in zip(bars, scores):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                       f'{score:.1f}', ha='center', va='bottom')
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
            
            # 2. Weighted contribution pie chart
            ax = axes[0, 1]
            weighted_scores = list(self.weighted_scores.values())
            factor_names = [f.name for f in self.assessment_factors.values()]
            ax.pie(weighted_scores, labels=factor_names, autopct='%1.0f%%')
            ax.set_title('Weighted Contribution by Factor')
            
            # 3. Criticality gauge
            ax = axes[1, 0]
            gauge_colors = ['#DC143C', '#FF6B6B', '#FFA500', '#FFD700', '#90EE90']
            gauge_bands = [85, 70, 50, 30, 0]
            gauge_labels = ['CL5', 'CL4', 'CL3', 'CL2', 'CL1']
            
            for i, (band, color, label) in enumerate(zip(gauge_bands, gauge_colors, gauge_labels)):
                if self.overall_score >= band:
                    ax.barh(0, band if i == 0 else gauge_bands[i-1] - band, 
                           left=band if i > 0 else 0, color=color, height=0.5)
                    break
            
            ax.barh(0, self.overall_score, color='darkblue', height=0.3, alpha=0.7,
                   label=f'Score: {self.overall_score:.1f}')
            ax.set_xlim(0, 100)
            ax.set_yticks([])
            ax.set_xlabel('Criticality Score')
            ax.set_title(f'Overall Criticality: {self.criticality_level.value}')
            ax.legend(loc='lower right')
            
            # 4. Industry comparison
            ax = axes[1, 1]
            industries = ['Medical', 'Automotive', 'Aerospace', 'Financial', 'General']
            typical_scores = [80, 75, 90, 65, 40]
            current_score = self.overall_score
            colors = ['red' if s > current_score else 'green' for s in typical_scores]
            bars = ax.bar(industries, typical_scores, color=colors, alpha=0.6)
            ax.axhline(y=current_score, color='blue', linestyle='--', 
                      label=f'Current: {current_score:.0f}')
            ax.set_ylabel('Typical Criticality Score')
            ax.set_title('Industry Benchmark Comparison')
            ax.set_ylim(0, 100)
            ax.legend()
            
            plt.tight_layout()
            plt.savefig(f'criticality_dashboard_{self.software_name.replace(" ", "_")}.png', dpi=150, bbox_inches='tight')
            print(f"[PLOT] Dashboard saved: 'criticality_dashboard_{self.software_name.replace(' ', '_')}.png'")
            plt.close()
            
        except Exception as e:
            print(f"[WARNING] Dashboard creation failed: {e}")
    
    def run_assessment(self, interactive: bool = True):
        """
        Run complete criticality assessment
        
        Parameters:
        -----------
        interactive : bool
            If True, prompts for user input; if False, uses defaults
        """
        print("\n" + "📊"*35)
        print("  STARTING CRITICALITY LEVEL ASSESSMENT")
        print("📊"*35)
        
        # Assess all factors
        self.assess_safety_impact(interactive)
        self.assess_financial_impact(interactive)
        self.assess_operational_impact(interactive)
        self.assess_regulatory_impact(interactive)
        self.assess_reputation_impact(interactive)
        self.assess_recovery_complexity(interactive)
        
        # Calculate score
        score, level = self.calculate_criticality_score()
        
        # Generate recommendations
        self.generate_recommendations()
        
        # Generate report
        self.generate_report()
        
        print("\n" + "📊"*35)
        print("  CRITICALITY ASSESSMENT COMPLETE")
        print("📊"*35)
        
        return score, level, self.recommendations


# ============================================================================
# QUICK START EXAMPLES
# ============================================================================

def quick_start_example():
    """Quick start example with defaults"""
    print("\n" + "="*70)
    print("  QUICK START EXAMPLE")
    print("="*70)
    
    assessor = CriticalityAssessor(
        software_name="Medical Diagnosis Assistant",
        software_description="AI-powered diagnostic support system",
        industry="medical",
        assessment_depth="standard"
    )
    
    score, level, recommendations = assessor.run_assessment(interactive=False)
    
    print(f"\n[RESULT] {level.value} (Score: {score:.1f}/100)")
    
    return assessor


def automotive_example():
    """Automotive software example"""
    print("\n" + "="*70)
    print("  AUTOMOTIVE EXAMPLE")
    print("="*70)
    
    assessor = CriticalityAssessor(
        software_name="Autonomous Emergency Braking",
        software_description="ADAS feature for automatic braking",
        industry="automotive",
        assessment_depth="comprehensive"
    )
    
    score, level, recommendations = assessor.run_assessment(interactive=False)
    
    return assessor


def custom_assessment():
    """Custom assessment with specific parameters"""
    print("\n" + "="*70)
    print("  CUSTOM ASSESSMENT EXAMPLE")
    print("="*70)
    
    assessor = CriticalityAssessor(
        software_name="Trading Algorithm",
        software_description="High-frequency trading system",
        industry="financial",
        assessment_depth="comprehensive"
    )
    
    score, level, recommendations = assessor.run_assessment(interactive=False)
    
    return assessor


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════════════════╗
║              CRITICALITY LEVEL ASSESSMENT MODULE                      ║
║                                                                        ║
║  Classification Levels (CL1-CL5):                                     ║
║  CL5: Critical - Life-critical systems                                ║
║  CL4: High - Safety-critical systems                                  ║
║  CL3: Moderate - Mission-critical systems                             ║
║  CL2: Low - Business-critical systems                                 ║
║  CL1: Minimal - Low-risk systems                                      ║
║                                                                        ║
║  Features:                                                            ║
║  ✓ Multi-factor Assessment (Safety, Financial, Operational)         ║
║  ✓ Industry-Specific Criteria (Medical, Automotive, Aerospace)       ║
║  ✓ Automated Scoring & Classification                                 ║
║  ✓ Actionable Recommendations                                         ║
║  ✓ Benchmark Comparison                                               ║
╚═══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Run examples
    quick_start_example()
    print("\n" + "-"*70 + "\n")
    automotive_example()
    print("\n" + "-"*70 + "\n")
    custom_assessment()
    
    print("\n" + "="*70)
    print("  PRODUCTION USAGE GUIDE")
    print("="*70)
    print("""
    1. Basic assessment:
       from criticality_assessor import CriticalityAssessor
       
       assessor = CriticalityAssessor(
           software_name="Your Software",
           software_description="Description",
           industry="medical",  # or 'automotive', 'aerospace', 'financial', 'general'
           assessment_depth="comprehensive"
       )
       
       score, level, recommendations = assessor.run_assessment(interactive=True)
    
    2. Check classification:
       if level == CriticalityLevel.CL5:
           print("CRITICAL - Requires formal safety case")
       elif level == CriticalityLevel.CL4:
           print("HIGH - Requires enhanced testing")
       # ... etc
    
    3. Review outputs:
       - criticality_assessment_*.txt - Detailed report
       - criticality_dashboard_*.png - Visual dashboard
    """)
    
    print("\n[SUCCESS] Criticality Level Assessment Module ready for production use!")
