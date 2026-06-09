"""
================================================================================
AI MODULE CRITICALITY MODULE - PRODUCTION READY
================================================================================
Purpose: Determine the criticality of AI modules and classify impact levels

Classification Levels:
- HIGH IMPACT: Module failure causes catastrophic consequences
- MEDIUM IMPACT: Module failure causes significant disruption  
- LOW IMPACT: Module failure causes minor inconvenience

Assessment Dimensions:
- Functional Criticality (What happens if this module fails?)
- Data Criticality (What data does this module handle?)
- User Impact (How many users are affected?)
- Business Impact (What is the financial/reputational impact?)
- Safety Impact (Could failure cause physical harm?)
- Compliance Impact (Are there regulatory requirements?)

Usage:
    classifier = AIModuleCriticality(modules_config)
    results = classifier.classify_all_modules()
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
    """AI module criticality levels"""
    HIGH = "High Impact"
    MEDIUM = "Medium Impact"
    LOW = "Low Impact"
    
    def get_color(self):
        """Get color for visualization"""
        colors = {
            "High Impact": "#DC143C",  # Crimson Red
            "Medium Impact": "#FFA500",  # Orange
            "Low Impact": "#90EE90"     # Light Green
        }
        return colors.get(self.value, "#808080")
    
    def get_priority(self):
        """Get V&V priority"""
        priorities = {
            "High Impact": "P0 - Critical",
            "Medium Impact": "P1 - High",
            "Low Impact": "P2 - Normal"
        }
        return priorities.get(self.value, "P3 - Low")
    
    def get_testing_rigor(self):
        """Get required testing rigor"""
        rigor = {
            "High Impact": "Comprehensive - Unit, Integration, System, Security, Performance",
            "Medium Impact": "Standard - Unit, Integration, System",
            "Low Impact": "Basic - Unit tests only"
        }
        return rigor.get(self.value, "Minimal testing")

@dataclass
class AIModule:
    """AI module data structure"""
    id: str
    name: str
    description: str
    module_type: str  # 'data_pipeline', 'feature_engineering', 'model_inference', 'post_processing', 'monitoring'
    dependencies: List[str]
    criticality_score: float = 0.0
    criticality_level: CriticalityLevel = CriticalityLevel.LOW
    assessment_details: Dict[str, Any] = field(default_factory=dict)
    recommendations: List[str] = field(default_factory=list)

@dataclass
class CriticalityFactor:
    """Criticality assessment factor"""
    name: str
    weight: float
    score: float
    justification: str
    sub_factors: Dict[str, float] = field(default_factory=dict)

# ============================================================================
# ASSESSMENT FRAMEWORK
# ============================================================================

CRITICALITY_FACTORS = {
    'functional_criticality': {
        'name': 'Functional Criticality',
        'weight': 0.20,
        'description': 'Impact of module failure on core functionality',
        'levels': {
            1: 'Non-essential, nice-to-have feature',
            2: 'Minor functionality degradation',
            3: 'Moderate functionality loss',
            4: 'Major functionality loss',
            5: 'Complete system failure'
        }
    },
    'data_criticality': {
        'name': 'Data Criticality',
        'weight': 0.15,
        'description': 'Sensitivity and importance of data handled',
        'levels': {
            1: 'Public/non-sensitive data',
            2: 'Internal business data',
            3: 'Confidential business data',
            4: 'PII or regulated data',
            5: 'Critical/IP/classified data'
        }
    },
    'user_impact': {
        'name': 'User Impact',
        'weight': 0.15,
        'description': 'Number and type of users affected',
        'levels': {
            1: '< 100 internal users',
            2: '100-1000 internal users',
            3: '1000-10000 external users',
            4: '10000-100000 external users',
            5: '> 100000 users or mission-critical'
        }
    },
    'business_impact': {
        'name': 'Business Impact',
        'weight': 0.15,
        'description': 'Financial and reputational impact',
        'levels': {
            1: '< $10K loss, minimal reputation impact',
            2: '$10K-$100K loss, local reputation impact',
            3: '$100K-$1M loss, industry reputation impact',
            4: '$1M-$10M loss, national reputation impact',
            5: '> $10M loss, global reputation impact'
        }
    },
    'safety_impact': {
        'name': 'Safety Impact',
        'weight': 0.20,
        'description': 'Potential for physical harm',
        'levels': {
            1: 'No safety impact',
            2: 'Minor discomfort possible',
            3: 'Reversible injury possible',
            4: 'Serious injury possible',
            5: 'Death or permanent disability'
        }
    },
    'compliance_impact': {
        'name': 'Compliance Impact',
        'weight': 0.15,
        'description': 'Regulatory and compliance requirements',
        'levels': {
            1: 'No compliance requirements',
            2: 'Basic record keeping',
            3: 'Standard compliance (GDPR basic)',
            4: 'Major compliance (HIPAA, SOC2)',
            5: 'Critical compliance (FDA, PCI, ISO 26262)'
        }
    }
}

# ============================================================================
# MODULE TYPE TEMPLATES
# ============================================================================

MODULE_TYPE_TEMPLATES = {
    'data_pipeline': {
        'name': 'Data Pipeline',
        'description': 'Ingestion, validation, and preprocessing of data',
        'typical_criticality': 'MEDIUM',
        'key_risks': ['Data quality', 'Data completeness', 'Latency']
    },
    'feature_engineering': {
        'name': 'Feature Engineering',
        'description': 'Feature extraction, transformation, and selection',
        'typical_criticality': 'MEDIUM',
        'key_risks': ['Feature drift', 'Missing features', 'Scaling issues']
    },
    'model_inference': {
        'name': 'Model Inference',
        'description': 'Core AI model prediction engine',
        'typical_criticality': 'HIGH',
        'key_risks': ['Accuracy', 'Latency', 'Bias', 'Adversarial attacks']
    },
    'post_processing': {
        'name': 'Post-Processing',
        'description': 'Output validation, formatting, and filtering',
        'typical_criticality': 'MEDIUM',
        'key_risks': ['Output corruption', 'Validation bypass']
    },
    'monitoring': {
        'name': 'Monitoring & Alerting',
        'description': 'Performance tracking, drift detection, alerting',
        'typical_criticality': 'MEDIUM',
        'key_risks': ['Missed alerts', 'False positives', 'Downtime']
    },
    'orchestration': {
        'name': 'Orchestration',
        'description': 'Workflow coordination and pipeline management',
        'typical_criticality': 'HIGH',
        'key_risks': ['Workflow failures', 'Deadlocks', 'Resource exhaustion']
    },
    'api_gateway': {
        'name': 'API Gateway',
        'description': 'Request routing, authentication, rate limiting',
        'typical_criticality': 'HIGH',
        'key_risks': ['Downtime', 'Security breaches', 'Rate limit bypass']
    }
}

# ============================================================================
# AI MODULE CRITICALITY CLASSIFIER
# ============================================================================

class AIModuleCriticality:
    """
    Comprehensive AI module criticality classification
    """
    
    def __init__(self, modules: List[Dict] = None, 
                 application_domain: str = 'general',
                 assessment_depth: str = 'comprehensive'):
        """
        Initialize AI Module Criticality Classifier
        
        Parameters:
        -----------
        modules : List[Dict]
            List of AI modules to classify
        application_domain : str
            'general', 'medical', 'automotive', 'financial', 'aerospace'
        assessment_depth : str
            'quick', 'standard', 'comprehensive'
        """
        print("="*70)
        print("  AI MODULE CRITICALITY MODULE - PRODUCTION READY")
        print("="*70)
        
        self.application_domain = application_domain
        self.assessment_depth = assessment_depth
        
        # Initialize modules
        self.modules = self._initialize_modules(modules)
        
        # Assessment results
        self.criticality_scores = {}
        self.high_impact_modules = []
        self.medium_impact_modules = []
        self.low_impact_modules = []
        
        print(f"\n[INIT] AI Module Criticality Classifier ready")
        print(f"[DOMAIN] {application_domain.upper()}")
        print(f"[DEPTH] {assessment_depth}")
        print(f"[MODULES] {len(self.modules)} modules to assess")
    
    def _initialize_modules(self, modules):
        """Initialize modules from config or create defaults"""
        if modules:
            module_objects = []
            for mod in modules:
                module_objects.append(AIModule(
                    id=mod.get('id', f"MOD-{len(module_objects)+1:03d}"),
                    name=mod.get('name', 'Unnamed Module'),
                    description=mod.get('description', ''),
                    module_type=mod.get('module_type', 'model_inference'),
                    dependencies=mod.get('dependencies', [])
                ))
            return module_objects
        else:
            # Create default modules based on domain
            return self._get_default_modules()
    
    def _get_default_modules(self):
        """Get default modules based on application domain"""
        default_modules = []
        
        if self.application_domain == 'medical':
            default_modules = [
                AIModule("MOD-001", "Patient Data Ingestion", "Medical data collection and validation", "data_pipeline", []),
                AIModule("MOD-002", "Diagnosis Model", "Core diagnostic AI model", "model_inference", ["MOD-001"]),
                AIModule("MOD-003", "Treatment Recommendation", "AI treatment suggestion engine", "model_inference", ["MOD-002"]),
                AIModule("MOD-004", "Clinical Decision Support", "CDS output formatting", "post_processing", ["MOD-002", "MOD-003"]),
                AIModule("MOD-005", "Patient Monitoring", "Real-time vital signs monitoring", "monitoring", ["MOD-002"]),
                AIModule("MOD-006", "Alert System", "Critical alert generation", "api_gateway", ["MOD-005"]),
            ]
        elif self.application_domain == 'automotive':
            default_modules = [
                AIModule("MOD-001", "Sensor Fusion", "Camera, radar, LiDAR data fusion", "data_pipeline", []),
                AIModule("MOD-002", "Object Detection", "Detect vehicles, pedestrians, obstacles", "model_inference", ["MOD-001"]),
                AIModule("MOD-003", "Path Planning", "Navigation and trajectory planning", "model_inference", ["MOD-002"]),
                AIModule("MOD-004", "Control System", "Vehicle control commands", "post_processing", ["MOD-003"]),
                AIModule("MOD-005", "Safety Monitor", "Fail-safe monitoring", "monitoring", ["MOD-002", "MOD-003", "MOD-004"]),
            ]
        elif self.application_domain == 'financial':
            default_modules = [
                AIModule("MOD-001", "Transaction Ingestion", "Real-time transaction processing", "data_pipeline", []),
                AIModule("MOD-002", "Fraud Detection", "Suspicious transaction detection", "model_inference", ["MOD-001"]),
                AIModule("MOD-003", "Risk Scoring", "Customer risk assessment", "model_inference", ["MOD-002"]),
                AIModule("MOD-004", "Alert Generation", "Fraud alerts and reporting", "post_processing", ["MOD-002", "MOD-003"]),
                AIModule("MOD-005", "Compliance Monitor", "Regulatory compliance tracking", "monitoring", ["MOD-001", "MOD-002"]),
            ]
        else:  # general
            default_modules = [
                AIModule("MOD-001", "Data Ingestion", "Data collection and validation", "data_pipeline", []),
                AIModule("MOD-002", "Feature Engineering", "Feature extraction and transformation", "feature_engineering", ["MOD-001"]),
                AIModule("MOD-003", "Model Inference", "Core prediction engine", "model_inference", ["MOD-002"]),
                AIModule("MOD-004", "Output Processing", "Result formatting and validation", "post_processing", ["MOD-003"]),
                AIModule("MOD-005", "API Gateway", "Request handling and routing", "api_gateway", ["MOD-004"]),
                AIModule("MOD-006", "Monitoring", "Performance and drift monitoring", "monitoring", ["MOD-003"]),
            ]
        
        return default_modules
    
    # ========================================================================
    # MODULE ASSESSMENT METHODS
    # ========================================================================
    
    def assess_functional_criticality(self, module: AIModule) -> Tuple[float, str]:
        """Assess functional criticality of a module"""
        base_score = 3  # Default moderate
        
        # Adjust based on module type
        if module.module_type in ['model_inference', 'orchestration', 'api_gateway']:
            base_score = 4
        elif module.module_type in ['data_pipeline', 'feature_engineering', 'post_processing']:
            base_score = 3
        else:
            base_score = 2
        
        # Adjust based on domain
        if self.application_domain in ['medical', 'aerospace']:
            base_score = min(5, base_score + 1)
        elif self.application_domain == 'automotive':
            if module.module_type == 'model_inference':
                base_score = 5
        
        # Adjust based on dependencies (modules others depend on)
        dependent_count = sum(1 for m in self.modules if module.id in m.dependencies)
        if dependent_count > 3:
            base_score = min(5, base_score + 1)
        elif dependent_count > 1:
            base_score = min(5, base_score + 0.5)
        
        justification = f"Module type '{module.module_type}' with {dependent_count} dependent modules"
        return base_score, justification
    
    def assess_data_criticality(self, module: AIModule) -> Tuple[float, str]:
        """Assess data criticality of a module"""
        base_score = 2
        
        if module.module_type == 'data_pipeline':
            base_score = 4
            justification = "Handles raw data ingestion and validation"
        elif module.module_type == 'model_inference':
            base_score = 3
            justification = "Processes features and produces predictions"
        elif module.module_type == 'monitoring':
            base_score = 3
            justification = "Handles sensitive performance metrics"
        else:
            justification = "Standard data handling"
        
        # Domain adjustment
        if self.application_domain == 'medical':
            if 'patient' in module.name.lower() or 'diagnosis' in module.name.lower():
                base_score = 5
                justification = "Handles sensitive patient data (PII/PHI)"
        elif self.application_domain == 'financial':
            if 'transaction' in module.name.lower() or 'fraud' in module.name.lower():
                base_score = 5
                justification = "Handles financial transaction data"
        
        return base_score, justification
    
    def assess_user_impact(self, module: AIModule) -> Tuple[float, str]:
        """Assess user impact of module failure"""
        base_score = 3
        
        if module.module_type == 'api_gateway':
            base_score = 5
            justification = "Affects all users - entry point failure"
        elif module.module_type == 'model_inference':
            base_score = 4
            justification = "Core functionality - affects most users"
        elif module.module_type == 'monitoring':
            base_score = 2
            justification = "Indirect user impact"
        else:
            justification = "Standard user impact"
        
        # Dependency impact
        dependent_count = sum(1 for m in self.modules if module.id in m.dependencies)
        if dependent_count > 0:
            base_score = min(5, base_score + 0.5)
            justification += f", affects {dependent_count} downstream modules"
        
        return base_score, justification
    
    def assess_business_impact(self, module: AIModule) -> Tuple[float, str]:
        """Assess business impact of module failure"""
        base_score = 3
        
        if module.module_type == 'model_inference':
            base_score = 4
            justification = "Core business logic - significant financial impact"
        elif module.module_type == 'api_gateway':
            base_score = 4
            justification = "Revenue-impacting - service availability"
        elif module.module_type == 'monitoring':
            base_score = 2
            justification = "Indirect business impact"
        else:
            justification = "Standard business impact"
        
        # Domain adjustment
        if self.application_domain == 'financial' and 'fraud' in module.name.lower():
            base_score = 5
            justification = "Critical for fraud prevention - high financial impact"
        elif self.application_domain == 'medical' and 'diagnosis' in module.name.lower():
            base_score = 5
            justification = "Critical for patient care - high liability impact"
        
        return base_score, justification
    
    def assess_safety_impact(self, module: AIModule) -> Tuple[float, str]:
        """Assess safety impact of module failure"""
        base_score = 1
        
        if self.application_domain == 'medical':
            if 'diagnosis' in module.name.lower() or 'treatment' in module.name.lower():
                base_score = 5
                justification = "Direct patient safety impact - potential harm"
            elif 'monitoring' in module.name.lower():
                base_score = 4
                justification = "Critical patient monitoring - safety critical"
            else:
                base_score = 3
                justification = "Indirect safety impact"
        
        elif self.application_domain == 'automotive':
            if 'control' in module.name.lower() or 'planning' in module.name.lower():
                base_score = 5
                justification = "Direct vehicle control - safety critical"
            elif 'detection' in module.name.lower():
                base_score = 4
                justification = "Object detection - safety relevant"
            else:
                base_score = 3
                justification = "Indirect safety impact"
        
        elif self.application_domain == 'aerospace':
            base_score = 5
            justification = "Aviation safety critical"
        
        else:
            justification = "No direct safety impact"
            base_score = 1
        
        return base_score, justification
    
    def assess_compliance_impact(self, module: AIModule) -> Tuple[float, str]:
        """Assess compliance impact of module failure"""
        base_score = 2
        
        if self.application_domain == 'medical':
            base_score = 5
            justification = "FDA/HIPAA compliance critical"
        elif self.application_domain == 'financial':
            if 'compliance' in module.name.lower() or 'fraud' in module.name.lower():
                base_score = 5
                justification = "SOX/PCI compliance critical"
            else:
                base_score = 4
                justification = "Financial regulations apply"
        elif self.application_domain == 'automotive':
            if 'safety' in module.name.lower():
                base_score = 5
                justification = "ISO 26262 compliance required"
            else:
                base_score = 3
                justification = "Automotive standards apply"
        else:
            justification = "Standard compliance requirements"
        
        return base_score, justification
    
    # ========================================================================
    # MODULE CLASSIFICATION
    # ========================================================================
    
    def classify_module(self, module: AIModule) -> AIModule:
        """
        Classify a single AI module
        """
        print(f"\n[ASSESSING] {module.id}: {module.name}")
        
        assessment_details = {}
        total_score = 0
        total_weight = 0
        
        # Assess each factor
        factors = [
            ('functional_criticality', self.assess_functional_criticality),
            ('data_criticality', self.assess_data_criticality),
            ('user_impact', self.assess_user_impact),
            ('business_impact', self.assess_business_impact),
            ('safety_impact', self.assess_safety_impact),
            ('compliance_impact', self.assess_compliance_impact)
        ]
        
        for factor_key, assessment_func in factors:
            score, justification = assessment_func(module)
            weight = CRITICALITY_FACTORS[factor_key]['weight']
            weighted_score = score * weight
            
            assessment_details[factor_key] = {
                'score': score,
                'weight': weight,
                'weighted': weighted_score,
                'justification': justification
            }
            
            total_score += weighted_score
            total_weight += weight
            
            print(f"   {CRITICALITY_FACTORS[factor_key]['name']}: {score}/5 → {weighted_score:.2f}")
        
        # Normalize to 0-100 scale
        normalized_score = (total_score / 5) * 100
        
        # Determine criticality level
        if normalized_score >= 70:
            level = CriticalityLevel.HIGH
        elif normalized_score >= 40:
            level = CriticalityLevel.MEDIUM
        else:
            level = CriticalityLevel.LOW
        
        module.criticality_score = normalized_score
        module.criticality_level = level
        module.assessment_details = assessment_details
        
        # Generate recommendations
        module.recommendations = self._generate_module_recommendations(module, level)
        
        print(f"   → SCORE: {normalized_score:.1f}/100 → {level.value}")
        
        return module
    
    def _generate_module_recommendations(self, module: AIModule, level: CriticalityLevel) -> List[str]:
        """Generate recommendations based on criticality level"""
        recommendations = []
        
        if level == CriticalityLevel.HIGH:
            recommendations.extend([
                f"Implement comprehensive testing for {module.name}",
                "Establish 24/7 monitoring and alerting",
                "Create fallback/redundancy mechanisms",
                "Conduct regular security assessments",
                "Document all failure scenarios and recovery procedures"
            ])
            
            # Factor-specific recommendations
            for factor_key, details in module.assessment_details.items():
                if details['score'] >= 4:
                    if factor_key == 'safety_impact':
                        recommendations.append(f"CRITICAL: {details['justification']} - Implement safety mechanisms")
                    elif factor_key == 'compliance_impact':
                        recommendations.append(f"COMPLIANCE: {details['justification']} - Ensure regulatory compliance")
            
        elif level == CriticalityLevel.MEDIUM:
            recommendations.extend([
                f"Implement standard testing for {module.name}",
                "Establish regular monitoring",
                "Document recovery procedures",
                "Conduct periodic security reviews"
            ])
        else:
            recommendations.extend([
                f"Implement basic unit tests for {module.name}",
                "Document basic functionality",
                "Monitor for major issues"
            ])
        
        return recommendations
    
    # ========================================================================
    # CLASSIFICATION ORCHESTRATION
    # ========================================================================
    
    def classify_all_modules(self):
        """
        Classify all AI modules
        """
        print("\n" + "="*70)
        print("  MODULE CRITICALITY CLASSIFICATION")
        print("="*70)
        
        classified_modules = []
        
        for module in self.modules:
            classified_module = self.classify_module(module)
            classified_modules.append(classified_module)
            
            # Track by level
            if classified_module.criticality_level == CriticalityLevel.HIGH:
                self.high_impact_modules.append(classified_module)
            elif classified_module.criticality_level == CriticalityLevel.MEDIUM:
                self.medium_impact_modules.append(classified_module)
            else:
                self.low_impact_modules.append(classified_module)
        
        self.modules = classified_modules
        
        # Print summary
        self._print_classification_summary()
        
        return self.modules
    
    def _print_classification_summary(self):
        """Print classification summary"""
        print("\n" + "="*70)
        print("  CLASSIFICATION SUMMARY")
        print("="*70)
        
        print(f"\n[HIGH IMPACT MODULES] ({len(self.high_impact_modules)})")
        for module in self.high_impact_modules:
            print(f"   🔴 {module.id}: {module.name} - Score: {module.criticality_score:.1f}")
            for rec in module.recommendations[:2]:
                print(f"      → {rec}")
        
        print(f"\n[MEDIUM IMPACT MODULES] ({len(self.medium_impact_modules)})")
        for module in self.medium_impact_modules:
            print(f"   🟠 {module.id}: {module.name} - Score: {module.criticality_score:.1f}")
        
        print(f"\n[LOW IMPACT MODULES] ({len(self.low_impact_modules)})")
        for module in self.low_impact_modules:
            print(f"   🟢 {module.id}: {module.name} - Score: {module.criticality_score:.1f}")
    
    # ========================================================================
    # REPORT GENERATION
    # ========================================================================
    
    def generate_criticality_report(self):
        """
        Generate comprehensive criticality report
        """
        print("\n" + "="*70)
        print("  AI MODULE CRITICALITY REPORT")
        print("="*70)
        
        # Overall statistics
        total_modules = len(self.modules)
        high_count = len(self.high_impact_modules)
        medium_count = len(self.medium_impact_modules)
        low_count = len(self.low_impact_modules)
        
        print(f"\n[OVERALL STATISTICS]")
        print(f"   Total modules assessed: {total_modules}")
        print(f"   High impact: {high_count} ({high_count/total_modules*100:.1f}%)")
        print(f"   Medium impact: {medium_count} ({medium_count/total_modules*100:.1f}%)")
        print(f"   Low impact: {low_count} ({low_count/total_modules*100:.1f}%)")
        
        # V&V resource allocation recommendation
        print(f"\n[V&V RESOURCE ALLOCATION]")
        print(f"   High impact modules: 50% of V&V budget")
        print(f"   Medium impact modules: 35% of V&V budget")
        print(f"   Low impact modules: 15% of V&V budget")
        
        # Testing strategy recommendation
        print(f"\n[TESTING STRATEGY]")
        for module in self.high_impact_modules[:3]:
            print(f"   🔴 {module.name}: {module.criticality_level.get_testing_rigor()}")
        
        # Deployment recommendation
        high_risk_modules = [m for m in self.high_impact_modules if m.criticality_score > 85]
        if high_risk_modules:
            print(f"\n[DEPLOYMENT RECOMMENDATION]")
            print(f"   ⚠️ CRITICAL: {len(high_risk_modules)} modules require immediate V&V attention")
            for module in high_risk_modules:
                print(f"      - {module.name} (Score: {module.criticality_score:.1f})")
        
        # Save report
        self._save_report()
        
        # Create dashboard
        self._create_dashboard()
        
        return self.modules
    
    def _save_report(self):
        """Save criticality report to file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"ai_module_criticality_report_{timestamp}.txt"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("AI MODULE CRITICALITY REPORT\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Application Domain: {self.application_domain}\n")
            f.write("="*70 + "\n\n")
            
            f.write("MODULE CLASSIFICATION:\n")
            for module in self.modules:
                f.write(f"\n  [{module.criticality_level.value}] {module.id}: {module.name}\n")
                f.write(f"    Score: {module.criticality_score:.1f}/100\n")
                f.write(f"    Type: {module.module_type}\n")
                f.write(f"    Dependencies: {', '.join(module.dependencies) if module.dependencies else 'None'}\n")
                
                f.write("\n    Factor Breakdown:\n")
                for factor_key, details in module.assessment_details.items():
                    f.write(f"      {CRITICALITY_FACTORS[factor_key]['name']}: {details['score']}/5\n")
                    f.write(f"        → {details['justification']}\n")
                
                f.write("\n    Recommendations:\n")
                for rec in module.recommendations[:3]:
                    f.write(f"      • {rec}\n")
        
        print(f"\n[SAVED] Report: '{filename}'")
    
    def _create_dashboard(self):
        """Create criticality dashboard visualization"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            
            # 1. Criticality distribution pie chart
            ax = axes[0, 0]
            counts = [len(self.high_impact_modules), len(self.medium_impact_modules), len(self.low_impact_modules)]
            labels = ['High Impact', 'Medium Impact', 'Low Impact']
            colors = ['#DC143C', '#FFA500', '#90EE90']
            ax.pie(counts, labels=labels, autopct='%1.0f%%', colors=colors, explode=(0.05, 0, 0))
            ax.set_title('Module Criticality Distribution')
            
            # 2. Module scores bar chart
            ax = axes[0, 1]
            module_names = [m.name[:15] for m in self.modules]
            scores = [m.criticality_score for m in self.modules]
            colors = ['red' if s >= 70 else 'orange' if s >= 40 else 'green' for s in scores]
            bars = ax.barh(module_names, scores, color=colors)
            ax.set_xlabel('Criticality Score')
            ax.set_title('Module Criticality Scores')
            ax.set_xlim(0, 100)
            for bar, score in zip(bars, scores):
                ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                       f'{score:.0f}', va='center')
            
            # 3. Factor importance heatmap for high-impact modules
            ax = axes[1, 0]
            if self.high_impact_modules:
                high_modules = self.high_impact_modules[:5]
                factor_names = [CRITICALITY_FACTORS[f]['name'][:12] for f in CRITICALITY_FACTORS.keys()]
                scores_matrix = []
                
                for module in high_modules:
                    module_scores = [module.assessment_details[f]['score'] for f in CRITICALITY_FACTORS.keys()]
                    scores_matrix.append(module_scores)
                
                im = ax.imshow(scores_matrix, cmap='RdYlGn_r', aspect='auto', vmin=1, vmax=5)
                ax.set_xticks(range(len(factor_names)))
                ax.set_yticks(range(len(high_modules)))
                ax.set_xticklabels(factor_names, rotation=45, ha='right')
                ax.set_yticklabels([m.name[:12] for m in high_modules])
                ax.set_title('Factor Scores - High Impact Modules')
                plt.colorbar(im, ax=ax, label='Score (1-5)')
            
            # 4. Criticality gauge
            ax = axes[1, 1]
            avg_score = np.mean([m.criticality_score for m in self.modules]) if self.modules else 0
            
            gauge_colors = ['#DC143C', '#FF6B6B', '#FFA500', '#FFD700', '#90EE90']
            gauge_bands = [80, 60, 40, 20, 0]
            gauge_labels = ['Critical', 'High', 'Medium', 'Low', 'Minimal']
            
            for i, (band, color, label) in enumerate(zip(gauge_bands, gauge_colors, gauge_labels)):
                if avg_score >= band:
                    ax.barh(0, band if i == 0 else gauge_bands[i-1] - band, 
                           left=band if i > 0 else 0, color=color, height=0.5)
                    ax.text(band/2 if i == 0 else band + (gauge_bands[i-1] - band)/2, 
                           0.3, label, ha='center', va='center', fontsize=9)
                    break
            
            ax.barh(0, avg_score, color='darkblue', height=0.3, alpha=0.7,
                   label=f'Avg Score: {avg_score:.1f}')
            ax.set_xlim(0, 100)
            ax.set_yticks([])
            ax.set_xlabel('Criticality Score')
            ax.set_title('Overall Module Criticality')
            ax.legend(loc='lower right')
            
            plt.tight_layout()
            plt.savefig(f'ai_module_criticality_dashboard.png', dpi=150, bbox_inches='tight')
            print("[PLOT] Dashboard saved: 'ai_module_criticality_dashboard.png'")
            plt.close()
            
        except Exception as e:
            print(f"[WARNING] Dashboard creation failed: {e}")
    
    def run_classification(self):
        """
        Run complete AI module criticality classification
        """
        print("\n" + "🎯"*35)
        print("  STARTING AI MODULE CRITICALITY CLASSIFICATION")
        print("🎯"*35)
        
        # Classify all modules
        self.classify_all_modules()
        
        # Generate report
        self.generate_criticality_report()
        
        print("\n" + "🎯"*35)
        print("  CLASSIFICATION COMPLETE")
        print("🎯"*35)
        
        return self.modules, self.high_impact_modules, self.medium_impact_modules, self.low_impact_modules


# ============================================================================
# QUICK START EXAMPLES
# ============================================================================

def medical_domain_example():
    """Medical domain example"""
    print("\n" + "="*70)
    print("  MEDICAL DOMAIN EXAMPLE")
    print("="*70)
    
    classifier = AIModuleCriticality(
        application_domain='medical',
        assessment_depth='comprehensive'
    )
    
    modules, high, medium, low = classifier.run_classification()
    
    return classifier


def automotive_domain_example():
    """Automotive domain example"""
    print("\n" + "="*70)
    print("  AUTOMOTIVE DOMAIN EXAMPLE")
    print("="*70)
    
    classifier = AIModuleCriticality(
        application_domain='automotive',
        assessment_depth='comprehensive'
    )
    
    modules, high, medium, low = classifier.run_classification()
    
    return classifier


def custom_modules_example():
    """Custom modules example"""
    print("\n" + "="*70)
    print("  CUSTOM MODULES EXAMPLE")
    print("="*70)
    
    custom_modules = [
        {
            'id': 'CUST-001',
            'name': 'Recommendation Engine',
            'description': 'Product recommendation system',
            'module_type': 'model_inference',
            'dependencies': []
        },
        {
            'id': 'CUST-002',
            'name': 'User Profile Service',
            'description': 'User data management',
            'module_type': 'data_pipeline',
            'dependencies': []
        },
        {
            'id': 'CUST-003',
            'name': 'Analytics Dashboard',
            'description': 'Business intelligence dashboard',
            'module_type': 'monitoring',
            'dependencies': ['CUST-001', 'CUST-002']
        }
    ]
    
    classifier = AIModuleCriticality(
        modules=custom_modules,
        application_domain='general',
        assessment_depth='standard'
    )
    
    modules, high, medium, low = classifier.run_classification()
    
    return classifier


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════════════════╗
║                 AI MODULE CRITICALITY MODULE                          ║
║                                                                        ║
║  Classifies AI modules into impact levels:                            ║
║  🔴 HIGH IMPACT - Critical, requires comprehensive V&V               ║
║  🟠 MEDIUM IMPACT - Important, requires standard V&V                  ║
║  🟢 LOW IMPACT - Minor, requires basic testing                        ║
║                                                                        ║
║  Assessment Factors:                                                  ║
║  ✓ Functional Criticality  ✓ Data Criticality                        ║
║  ✓ User Impact             ✓ Business Impact                         ║
║  ✓ Safety Impact           ✓ Compliance Impact                       ║
╚═══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Run examples
    medical_domain_example()
    print("\n" + "-"*70 + "\n")
    automotive_domain_example()
    print("\n" + "-"*70 + "\n")
    custom_modules_example()
    
    print("\n" + "="*70)
    print("  PRODUCTION USAGE GUIDE")
    print("="*70)
    print("""
    1. Basic classification:
       from ai_module_criticality import AIModuleCriticality
       
       classifier = AIModuleCriticality(
           application_domain='medical',  # or 'automotive', 'financial', 'aerospace'
           assessment_depth='comprehensive'
       )
       
       modules, high, medium, low = classifier.run_classification()
    
    2. Custom modules:
       modules = [
           {'id': 'MOD-001', 'name': 'Fraud Detection', 'module_type': 'model_inference'},
           {'id': 'MOD-002', 'name': 'Data Pipeline', 'module_type': 'data_pipeline'},
       ]
       
       classifier = AIModuleCriticality(modules=modules, application_domain='financial')
    
    3. V&V planning:
       for module in high:
           print(f"High priority: {module.name}")
           print(f"  Testing: {module.criticality_level.get_testing_rigor()}")
    
    4. Review outputs:
       - ai_module_criticality_report_*.txt - Detailed report
       - ai_module_criticality_dashboard.png - Visual dashboard
    """)
    
    print("\n[SUCCESS] AI Module Criticality Module ready for production use!")
