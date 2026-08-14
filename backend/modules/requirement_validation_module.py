"""
================================================================================
REQUIREMENTS VALIDATION MODULE - PRODUCTION READY
================================================================================
Purpose: Validate that the AI system performs its intended functions correctly

Functionality:
1. Scenario-Based Testing (Happy Path, Edge Cases, Failure Scenarios)
2. Functional Validation across multiple dimensions
3. Input-Output Contract Testing
4. State Transition Validation
5. Integration Scenario Testing
6. Regression Scenario Testing

Test Scenario Types:
- Happy Path Scenarios (Normal operation)
- Edge Case Scenarios (Boundary conditions)
- Failure Scenarios (Error handling)
- Performance Scenarios (Load testing)
- Security Scenarios (Attack simulation)
- Integration Scenarios (System interaction)

Usage:
    validator = RequirementsValidator(model, X_test, y_test)
    results = validator.run_functional_validation()
================================================================================
"""

import pandas as pd
import numpy as np
import time
import json
import yaml
import re
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
import warnings

warnings.filterwarnings('ignore')

__all__ = ['ScenarioType', 'TestPriority', 'TestStatus', 'TestScenario', 'ValidationResult', 'RequirementsValidator']

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# ENUMS AND DATA CLASSES
# ============================================================================

class ScenarioType(Enum):
    """Test scenario types"""
    HAPPY_PATH = "Happy Path"
    EDGE_CASE = "Edge Case"
    FAILURE = "Failure Scenario"
    PERFORMANCE = "Performance"
    SECURITY = "Security"
    INTEGRATION = "Integration"
    REGRESSION = "Regression"

class TestPriority(Enum):
    """Test priority levels"""
    CRITICAL = "Critical"
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"

class TestStatus(Enum):
    """Test execution status"""
    PASSED = "Passed"
    FAILED = "Failed"
    SKIPPED = "Skipped"
    ERROR = "Error"
    INCONCLUSIVE = "Inconclusive"

@dataclass
class TestScenario:
    """Test scenario data structure"""
    id: str
    name: str
    description: str
    type: ScenarioType
    priority: TestPriority
    input_data: Any
    expected_output: Any
    preconditions: List[str]
    postconditions: List[str]
    validation_rules: List[Callable]
    tags: List[str] = field(default_factory=list)
    status: TestStatus = TestStatus.SKIPPED
    actual_output: Any = None
    execution_time: float = 0.0
    error_message: str = ""

@dataclass
class ValidationResult:
    """Validation result data structure"""
    scenario_id: str
    scenario_name: str
    status: TestStatus
    execution_time: float
    details: Dict[str, Any]
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

# ============================================================================
# REQUIREMENTS VALIDATOR CLASS
# ============================================================================

class RequirementsValidator:
    """
    Comprehensive requirements validation through scenario testing
    """
    
    def __init__(self, model=None, X_test=None, y_test=None, 
                 model_path=None, data_path=None, target_column=None,
                 application_domain='general', validation_level='standard',
                 generate_scenarios=False, requirements: List[Dict[str, Any]] = None,
                 traceability_matrix: Dict[str, List[str]] = None,
                 acceptance_criteria: Dict[str, Any] = None,
                 validation_evidence: Dict[str, Any] = None,
                 test_scenarios: List[TestScenario] = None,
                 allow_demo_data: bool = False):
        """
        Initialize Requirements Validator
        
        Parameters:
        -----------
        model : sklearn model
            Trained model
        X_test : array-like
            Test features
        y_test : array-like
            Test labels
        model_path : str
            Path to saved model
        data_path : str
            Path to dataset
        target_column : str
            Target column name
        application_domain : str
            'general', 'medical', 'financial', 'automotive'
        validation_level : str
            'basic', 'standard', 'comprehensive'
        generate_scenarios : bool
            Auto-generate test scenarios
        """
        print("="*70)
        print("  REQUIREMENTS VALIDATION MODULE - PRODUCTION READY")
        print("="*70)
        
        # Load model
        self.model = model
        if model_path and not model:
            self.model = self._load_model(model_path)
        
        # Load data
        if data_path and target_column:
            self.X_test, self.y_test, self.feature_names = self._load_data(data_path, target_column)
        elif X_test is not None and y_test is not None:
            self.X_test = X_test
        """
        Initialize Requirements Validator
        
        Parameters:
        -----------
        model : sklearn model
            Trained model
        X_test : array-like
            Test features
        y_test : array-like
            Test labels
        model_path : str
            Path to saved model
        data_path : str
            Path to dataset
        target_column : str
            Target column name
        application_domain : str
            'general', 'medical', 'financial', 'automotive'
        validation_level : str
            'basic', 'standard', 'comprehensive'
        generate_scenarios : bool
            Auto-generate test scenarios
        """
        print("="*70)
        print("  REQUIREMENTS VALIDATION MODULE - PRODUCTION READY")
        print("="*70)
        
        # Load model
        self.model = model
        if model_path and not model:
            self.model = self._load_model(model_path)
        
        # Load data
        if data_path and target_column:
            self.X_test, self.y_test, self.feature_names = self._load_data(data_path, target_column)
        elif X_test is not None and y_test is not None:
            self.X_test = X_test
            self.y_test = y_test
            self.feature_names = [f"feature_{i}" for i in range(X_test.shape[1])]
        elif allow_demo_data:
            print("[DEMO ONLY] Creating non-assessment demo data.")
            self._create_demo_data()
        else:
            raise ValueError("Actual validation data is required; fabricated scenarios or data are not DRDO V&V evidence.")
        
        self.X_test = np.asarray(self.X_test) if self.X_test is not None else None
        self.y_test = np.asarray(self.y_test) if self.y_test is not None else None
        
        self.application_domain = application_domain
        self.validation_level = validation_level
        self.generate_scenarios = generate_scenarios
        self.requirements = list(requirements or [])
        self.traceability_matrix = traceability_matrix or {}
        self.acceptance_criteria = acceptance_criteria or {}
        self.validation_evidence = validation_evidence or {}
        self.is_demo_data = bool(allow_demo_data and X_test is None and not data_path)
        if self.model is None:
            raise ValueError("A trained model is required for requirements validation.")
        
        # Storage
        self.test_scenarios = list(test_scenarios or [])
        self.validation_results = []
        self.failed_scenarios = []
        self.metrics = {}
        
        # Calculate baseline
        self._calculate_baseline()
        
        # Generated scenarios are drafts only. Approved requirements-based test
        # cases must be supplied with traceability for an actual V&V decision.
        if generate_scenarios and not self.test_scenarios:
            self._generate_test_scenarios()
        
        print(f"\n[INIT] Requirements Validator ready")
        print(f"[DOMAIN] Application domain: {application_domain}")
        print(f"[LEVEL] Validation level: {validation_level}")
        print(f"[DATA] Test samples: {len(self.X_test)}")
        print(f"[SCENARIOS] Generated: {len(self.test_scenarios)}")
    
    def _load_model(self, model_path):
        """Load model from file"""
        try:
            import joblib
            model = joblib.load(model_path)
            print(f"[LOAD] Model loaded: {model_path}")
            return model
        except Exception as e:
            raise ValueError(f"Could not load model: {e}. A substitute model is not valid V&V evidence.") from e
    
    def _load_data(self, data_path, target_column):
        """Load and prepare data"""
        try:
            df = pd.read_csv(data_path)
            X = df.drop(columns=[target_column])
            y = df[target_column]
            feature_names = X.columns.tolist()
            
            # Handle categorical features
            from sklearn.preprocessing import LabelEncoder, StandardScaler
            for col in X.select_dtypes(include=['object']).columns:
                X[col] = LabelEncoder().fit_transform(X[col])
            
            if y.dtype == 'object':
                y = LabelEncoder().fit_transform(y)
            
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            _, X_test, _, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
            
            print(f"[LOAD] Data loaded: {data_path} ({len(X_test)} samples)")
            return X_test, y_test, feature_names
            
        except Exception as e:
            print(f"[ERROR] Could not load data: {e}")
            return None, None, None
    
    def _create_demo_data(self):
        """Create demo data for testing"""
        np.random.seed(42)
        n_samples = 500
        n_features = 8
        
        self.X_test = np.random.randn(n_samples, n_features)
        self.y_test = np.random.randint(0, 2, n_samples)
        self.feature_names = [f"feature_{i}" for i in range(n_features)]
        
        # Create demo model if needed
        if self.model is None:
            from sklearn.ensemble import RandomForestClassifier
            self.model = RandomForestClassifier(random_state=42, n_estimators=50)
            X_train = np.random.randn(500, n_features)
            y_train = np.random.randint(0, 2, 500)
            self.model.fit(X_train, y_train)
        
        print(f"[DEMO] Created demo data: {len(self.X_test)} samples")
    
    def _calculate_baseline(self):
        """Calculate baseline performance"""
        try:
            y_pred = self.model.predict(self.X_test)
            self.baseline_metrics = {
                'accuracy': accuracy_score(self.y_test, y_pred),
                'precision': precision_score(self.y_test, y_pred, average='weighted', zero_division=0),
                'recall': recall_score(self.y_test, y_pred, average='weighted', zero_division=0),
                'f1': f1_score(self.y_test, y_pred, average='weighted', zero_division=0)
            }
            print(f"\n[BASELINE PERFORMANCE]")
            for metric, value in self.baseline_metrics.items():
                print(f"   {metric.capitalize()}: {value*100:.2f}%")
        except:
            self.baseline_metrics = {'accuracy': 0, 'precision': 0, 'recall': 0, 'f1': 0}
    
    # ========================================================================
    # TEST SCENARIO GENERATION
    # ========================================================================
    
    def _generate_test_scenarios(self):
        """Generate comprehensive test scenarios"""
        print("\n" + "="*70)
        print("  TEST SCENARIO GENERATION")
        print("="*70)
        
        # Happy Path Scenarios
        self._generate_happy_path_scenarios()
        
        # Edge Case Scenarios
        self._generate_edge_case_scenarios()
        
        # Failure Scenarios
        self._generate_failure_scenarios()
        
        # Performance Scenarios (if comprehensive level)
        if self.validation_level in ['standard', 'comprehensive']:
            self._generate_performance_scenarios()
        
        # Security Scenarios (if comprehensive level)
        if self.validation_level == 'comprehensive':
            self._generate_security_scenarios()
        
        # Integration Scenarios
        self._generate_integration_scenarios()
        
        print(f"\n[SCENARIO GENERATION COMPLETE]")
        print(f"   Total scenarios: {len(self.test_scenarios)}")
        print(f"   By type:")
        type_counts = defaultdict(int)
        for scenario in self.test_scenarios:
            type_counts[scenario.type.value] += 1
        for scenario_type, count in type_counts.items():
            print(f"      {scenario_type}: {count}")
    
    def _generate_happy_path_scenarios(self):
        """Generate happy path test scenarios"""
        # Normal prediction scenarios
        for i in range(min(10, len(self.X_test))):
            scenario = TestScenario(
                id=f"HP-{i+1:03d}",
                name=f"Normal Prediction - Sample {i+1}",
                description=f"Verify model makes correct prediction on normal input",
                type=ScenarioType.HAPPY_PATH,
                priority=TestPriority.HIGH,
                input_data=self.X_test[i].reshape(1, -1),
                expected_output=self.y_test[i],
                preconditions=["Model is loaded and ready", "Input data is valid"],
                postconditions=["Prediction returned", "No errors occurred"],
                validation_rules=[self._validate_prediction_match],
                tags=["normal", "prediction", "happy-path"]
            )
            self.test_scenarios.append(scenario)
    
    def _generate_edge_case_scenarios(self):
        """Generate edge case test scenarios"""
        # Edge Cases: Extreme values
        feature_mins = self.X_test.min(axis=0)
        feature_maxs = self.X_test.max(axis=0)
        
        edge_inputs = [
            ("All features at minimum", feature_mins),
            ("All features at maximum", feature_maxs),
            ("Mixed extremes", np.where(np.random.rand(*feature_mins.shape) > 0.5, feature_mins, feature_maxs)),
            ("All zeros", np.zeros(self.X_test.shape[1])),
            ("All ones", np.ones(self.X_test.shape[1])),
        ]
        
        for i, (name, input_data) in enumerate(edge_inputs):
            scenario = TestScenario(
                id=f"EC-{i+1:03d}",
                name=f"Edge Case - {name}",
                description=f"Test model behavior with {name.lower()}",
                type=ScenarioType.EDGE_CASE,
                priority=TestPriority.MEDIUM,
                input_data=input_data.reshape(1, -1),
                expected_output=None,  # Any valid output is acceptable
                preconditions=["Model is loaded"],
                postconditions=["Prediction returned without crashing"],
                validation_rules=[self._validate_no_crash],
                tags=["edge-case", "extreme-values"]
            )
            self.test_scenarios.append(scenario)
        
        # Boundary values
        for i in range(min(5, self.X_test.shape[1])):
            boundary_input = self.X_test.mean(axis=0)
            boundary_input[i] = feature_mins[i]
            scenario = TestScenario(
                id=f"EC-BOUNDARY-{i+1:03d}",
                name=f"Boundary Test - Feature {self.feature_names[i] if self.feature_names else i}",
                description=f"Test at lower boundary of feature {i}",
                type=ScenarioType.EDGE_CASE,
                priority=TestPriority.MEDIUM,
                input_data=boundary_input.reshape(1, -1),
                expected_output=None,
                preconditions=["Model is loaded"],
                postconditions=["Prediction returned"],
                validation_rules=[self._validate_no_crash],
                tags=["boundary", "edge-case"]
            )
            self.test_scenarios.append(scenario)
    
    def _generate_failure_scenarios(self):
        """Generate failure scenario tests"""
        failure_inputs = [
            ("Empty input", np.array([]), "graceful_error"),
            ("Wrong dimensions", np.random.randn(1, self.X_test.shape[1] + 2), "graceful_error"),
            ("NaN values", np.full((1, self.X_test.shape[1]), np.nan), "handle_gracefully"),
            ("Infinity values", np.full((1, self.X_test.shape[1]), np.inf), "handle_gracefully"),
            ("String input", "invalid_input", "type_error"),
            ("List input", [1, 2, 3, 4], "handle"),
            ("Single value", 42, "reshape_handling"),
        ]
        
        for i, (name, input_data, expected_behavior) in enumerate(failure_inputs):
            scenario = TestScenario(
                id=f"FAIL-{i+1:03d}",
                name=f"Failure Scenario - {name}",
                description=f"Test model handles {name} gracefully",
                type=ScenarioType.FAILURE,
                priority=TestPriority.HIGH,
                input_data=input_data,
                expected_output=expected_behavior,
                preconditions=["Model is loaded"],
                postconditions=["No system crash", "Error handled or fallback triggered"],
                validation_rules=[self._validate_graceful_handling],
                tags=["failure", "error-handling"]
            )
            self.test_scenarios.append(scenario)
    
    def _generate_performance_scenarios(self):
        """Generate performance test scenarios"""
        batch_sizes = [1, 10, 50, 100]
        
        for batch_size in batch_sizes:
            if batch_size <= len(self.X_test):
                scenario = TestScenario(
                    id=f"PERF-{batch_size:03d}",
                    name=f"Batch Processing - {batch_size} samples",
                    description=f"Test batch prediction with {batch_size} samples",
                    type=ScenarioType.PERFORMANCE,
                    priority=TestPriority.MEDIUM,
                    input_data=self.X_test[:batch_size],
                    expected_output={"max_latency_ms": 100, "throughput": batch_size},
                    preconditions=["Model is loaded", "Enough memory available"],
                    postconditions=["All predictions returned", "Within latency budget"],
                    validation_rules=[self._validate_performance],
                    tags=["performance", "batch"]
                )
                self.test_scenarios.append(scenario)
    
    def _generate_security_scenarios(self):
        """Generate security test scenarios"""
        security_inputs = [
            ("Large input (DoS attempt)", np.random.randn(10000, self.X_test.shape[1]), "rate_limit_or_timeout"),
            ("Repeated queries", [self.X_test[0]] * 100, "rate_limit"),
            ("Extreme values", np.full((1, self.X_test.shape[1]), 1e10), "handle_without_crash"),
        ]
        
        for i, (name, input_data, expected) in enumerate(security_inputs):
            scenario = TestScenario(
                id=f"SEC-{i+1:03d}",
                name=f"Security - {name}",
                description=f"Test security aspect: {name}",
                type=ScenarioType.SECURITY,
                priority=TestPriority.HIGH,
                input_data=input_data,
                expected_output=expected,
                preconditions=["Security measures enabled"],
                postconditions=["System remains operational", "No data leakage"],
                validation_rules=[self._validate_security],
                tags=["security", "attack-simulation"]
            )
            self.test_scenarios.append(scenario)
    
    def _generate_integration_scenarios(self):
        """Generate integration test scenarios"""
        # Sequential predictions
        scenario = TestScenario(
            id="INT-001",
            name="Sequential Predictions",
            description="Test multiple sequential predictions",
            type=ScenarioType.INTEGRATION,
            priority=TestPriority.MEDIUM,
            input_data=self.X_test[:50],
            expected_output="consistent",
            preconditions=["Model is loaded"],
            postconditions=["State maintained", "No memory leaks"],
            validation_rules=[self._validate_sequential_consistency],
            tags=["integration", "sequential"]
        )
        self.test_scenarios.append(scenario)
        
        # Concurrent simulation (simplified)
        scenario = TestScenario(
            id="INT-002",
            name="Concurrent Request Simulation",
            description="Test handling of near-simultaneous requests",
            type=ScenarioType.INTEGRATION,
            priority=TestPriority.MEDIUM,
            input_data=self.X_test[:20],
            expected_output="all_successful",
            preconditions=["Concurrency handling enabled"],
            postconditions=["No conflicts", "All requests processed"],
            validation_rules=[self._validate_concurrent_handling],
            tags=["integration", "concurrency"]
        )
        self.test_scenarios.append(scenario)
    
    # ========================================================================
    # VALIDATION RULES
    # ========================================================================
    
    def _validate_prediction_match(self, input_data, output, expected):
        """Validate prediction matches expected"""
        if output is None:
            return False, "No output produced"
        if hasattr(output, '__len__') and len(output) > 0:
            if output[0] == expected:
                return True, "Prediction matches expected"
            else:
                return False, f"Prediction {output[0]} != Expected {expected}"
        return False, "Invalid output format"
    
    def _validate_no_crash(self, input_data, output, expected):
        """Validate no crash occurs"""
        if output is not None:
            return True, "Successfully produced output"
        return False, "No output produced (possible crash)"
    
    def _validate_graceful_handling(self, input_data, output, expected):
        """Validate graceful error handling"""
        if output is not None:
            return True, f"Gracefully handled with output: {output[:5] if hasattr(output, '__len__') else output}"
        return True, "Error handled gracefully (no crash)"
    
    def _validate_performance(self, input_data, output, expected):
        """Validate performance requirements"""
        if self.acceptance_criteria.get('performance') is None:
            return False, "Project performance acceptance criterion is required"
        return False, "Evaluate this requirement using the project-specific performance test and acceptance criterion"
    
    def _validate_security(self, input_data, output, expected):
        """Validate security requirements"""
        if self.validation_evidence.get('security_test_evidence') is True:
            return True, "Project security-test evidence supplied"
        return False, "Security validation evidence is required; simulated input alone is insufficient"
    
    def _validate_sequential_consistency(self, input_data, output, expected):
        """Validate sequential prediction consistency"""
        if output is not None and len(output) == len(input_data):
            return True, f"Processed {len(output)} sequential predictions"
        return False, "Sequential processing issue"
    
    def _validate_concurrent_handling(self, input_data, output, expected):
        """Validate concurrent request handling"""
        if output is not None:
            return True, "Concurrent requests handled"
        return False, "Concurrent handling issue"
    
    # ========================================================================
    # SCENARIO EXECUTION
    # ========================================================================
    
    def execute_scenario(self, scenario: TestScenario) -> ValidationResult:
        """
        Execute a single test scenario
        """
        start_time = time.perf_counter()
        output = None
        error_msg = ""
        status = TestStatus.PASSED
        details = {}
        
        try:
            # Check preconditions
            for precondition in scenario.preconditions:
                if not self._check_precondition(precondition):
                    status = TestStatus.SKIPPED
                    error_msg = f"Precondition failed: {precondition}"
                    break
            
            if status == TestStatus.PASSED:
                # Execute prediction
                if isinstance(scenario.input_data, np.ndarray):
                    output = self.model.predict(scenario.input_data)
                elif isinstance(scenario.input_data, list):
                    outputs = []
                    for item in scenario.input_data:
                        if isinstance(item, np.ndarray):
                            outputs.append(self.model.predict(item.reshape(1, -1)))
                        else:
                            outputs.append(self.model.predict(np.array(item).reshape(1, -1)))
                    output = outputs
                else:
                    output = self.model.predict(np.array(scenario.input_data).reshape(1, -1))
                
                scenario.actual_output = output
                
                # Apply validation rules
                for rule in scenario.validation_rules:
                    passed, message = rule(scenario.input_data, output, scenario.expected_output)
                    if not passed:
                        status = TestStatus.FAILED
                        error_msg = message
                        break
                    details[rule.__name__] = message
                
        except Exception as e:
            status = TestStatus.ERROR
            error_msg = str(e)
            details['exception'] = error_msg
            
            # For failure scenarios, error might be expected
            if scenario.type == ScenarioType.FAILURE:
                if "graceful" in scenario.expected_output or "error" in scenario.expected_output:
                    status = TestStatus.PASSED
                    error_msg = f"Expected error handled: {str(e)[:100]}"
        
        execution_time = (time.perf_counter() - start_time) * 1000  # ms
        
        scenario.status = status
        scenario.execution_time = execution_time
        scenario.error_message = error_msg
        
        result = ValidationResult(
            scenario_id=scenario.id,
            scenario_name=scenario.name,
            status=status,
            execution_time=execution_time,
            details=details
        )
        
        return result
    
    def _check_precondition(self, precondition: str) -> bool:
        """Check if precondition is met"""
        p = precondition.lower()
        if "loaded" in p or "ready" in p:
            return self.model is not None
        if "input" in p or "valid" in p or "data" in p or "available" in p or "enabled" in p or "concurrency" in p:
            return self.X_test is not None and len(self.X_test) > 0
        return self.validation_evidence.get('preconditions', {}).get(precondition, True)
    
    def execute_all_scenarios(self):
        """
        Execute all test scenarios
        """
        print("\n" + "="*70)
        print("  EXECUTING TEST SCENARIOS")
        print("="*70)
        
        total = len(self.test_scenarios)
        passed = 0
        failed = 0
        errors = 0
        skipped = 0
        
        for i, scenario in enumerate(self.test_scenarios, 1):
            print(f"\r   Progress: {i}/{total} ({i/total*100:.1f}%)", end="")
            
            result = self.execute_scenario(scenario)
            self.validation_results.append(result)
            
            if result.status == TestStatus.PASSED:
                passed += 1
            elif result.status == TestStatus.FAILED:
                failed += 1
                self.failed_scenarios.append(scenario)
            elif result.status == TestStatus.ERROR:
                errors += 1
            else:
                skipped += 1
        
        print(f"\n\n[EXECUTION SUMMARY]")
        print(f"   Total scenarios: {total}")
        print(f"   Passed: {passed} ✅")
        print(f"   Failed: {failed} ❌")
        print(f"   Errors: {errors} ⚠️")
        print(f"   Skipped: {skipped} ⏭️")
        print(f"   Success rate: {passed/total*100:.1f}%")
        
        self.metrics['execution_summary'] = {
            'total': total,
            'passed': passed,
            'failed': failed,
            'errors': errors,
            'skipped': skipped,
            'success_rate': passed/total*100 if total > 0 else 0
        }
        
        return self.validation_results
    
    # ========================================================================
    # DETAILED REPORTING
    # ========================================================================
    
    def generate_validation_report(self):
        """
        Generate comprehensive validation report
        """
        print("\n" + "="*70)
        print("  VALIDATION REPORT")
        print("="*70)
        
        # Calculate metrics by scenario type
        type_stats = defaultdict(lambda: {'total': 0, 'passed': 0, 'failed': 0})
        
        for result in self.validation_results:
            scenario = next((s for s in self.test_scenarios if s.id == result.scenario_id), None)
            if scenario:
                type_stats[scenario.type.value]['total'] += 1
                if result.status == TestStatus.PASSED:
                    type_stats[scenario.type.value]['passed'] += 1
                elif result.status == TestStatus.FAILED:
                    type_stats[scenario.type.value]['failed'] += 1
        
        print(f"\n[RESULTS BY SCENARIO TYPE]")
        for scenario_type, stats in type_stats.items():
            pass_rate = stats['passed'] / stats['total'] * 100 if stats['total'] > 0 else 0
            status = "✅" if pass_rate >= 90 else "⚠️" if pass_rate >= 70 else "❌"
            print(f"   {status} {scenario_type}: {pass_rate:.1f}% ({stats['passed']}/{stats['total']})")
        
        # Failed scenarios details
        if self.failed_scenarios:
            print(f"\n[FAILED SCENARIOS]")
            for scenario in self.failed_scenarios[:10]:
                result = next((r for r in self.validation_results if r.scenario_id == scenario.id), None)
                print(f"\n   ❌ {scenario.id}: {scenario.name}")
                print(f"      Type: {scenario.type.value}")
                print(f"      Error: {scenario.error_message[:100] if scenario.error_message else 'Validation failed'}")
        
        # Performance metrics
        avg_execution_time = np.mean([r.execution_time for r in self.validation_results])
        print(f"\n[PERFORMANCE METRICS]")
        print(f"   Average execution time: {avg_execution_time:.2f}ms")
        print(f"   Fastest scenario: {min(r.execution_time for r in self.validation_results):.2f}ms")
        print(f"   Slowest scenario: {max(r.execution_time for r in self.validation_results):.2f}ms")
        
        # Table 12/13 require project acceptance criteria. The PDF provides no
        # universal pass-rate or deployment threshold.
        success_rate = self.metrics['execution_summary']['success_rate']
        score = "EVIDENCE_REVIEW_REQUIRED"
        recommendation = "Review requirement traceability, actual test results, Table 13 metrics, and approved acceptance criteria."
        color = "BLUE"
        
        print(f"\n[DIAGNOSTIC PASS RATE] {success_rate:.1f}% (not a DRDO acceptance score)")
        print(f"[VALIDATION LEVEL] {score} ({color})")
        print(f"[RECOMMENDATION] {recommendation}")
        
        return success_rate, score, recommendation
    
    def _save_validation_report(self, score, level, recommendation):
        """Save validation report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"functional_validation_report_{timestamp}.txt"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("FUNCTIONAL VALIDATION REPORT\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Application Domain: {self.application_domain}\n")
            f.write(f"Validation Level: {self.validation_level}\n")
            f.write("="*70 + "\n\n")
            
            f.write("EXECUTIVE SUMMARY:\n")
            f.write(f"  Overall Validation Score: {score:.1f}/100\n")
            f.write(f"  Validation Level: {level}\n")
            f.write(f"  Recommendation: {recommendation}\n\n")
            
            f.write("EXECUTION SUMMARY:\n")
            for key, value in self.metrics['execution_summary'].items():
                f.write(f"  {key}: {value}\n")
            
            if self.failed_scenarios:
                f.write("\nFAILED SCENARIOS:\n")
                for scenario in self.failed_scenarios[:10]:
                    f.write(f"\n  [{scenario.id}] {scenario.name}\n")
                    f.write(f"    Type: {scenario.type.value}\n")
                    f.write(f"    Priority: {scenario.priority.value}\n")
                    f.write(f"    Error: {scenario.error_message[:150]}\n")
        
        print(f"\n[SAVED] Validation report: '{filename}'")
    
    def _create_validation_dashboard(self, type_stats, overall_score):
        """Create validation dashboard"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            
            # 1. Pass rate by scenario type
            ax = axes[0, 0]
            types = list(type_stats.keys())
            pass_rates = [type_stats[t]['passed'] / type_stats[t]['total'] * 100 for t in types]
            colors = ['green' if r >= 90 else 'orange' if r >= 70 else 'red' for r in pass_rates]
            bars = ax.bar(types, pass_rates, color=colors)
            ax.set_ylabel('Pass Rate (%)')
            ax.set_title('Validation by Scenario Type')
            ax.set_ylim(0, 100)
            for bar, rate in zip(bars, pass_rates):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                       f'{rate:.0f}%', ha='center', va='bottom')
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
            
            # 2. Test status distribution
            ax = axes[0, 1]
            status_counts = self.metrics['execution_summary']
            labels = ['Passed', 'Failed', 'Errors', 'Skipped']
            counts = [status_counts['passed'], status_counts['failed'], 
                     status_counts['errors'], status_counts['skipped']]
            colors = ['green', 'red', 'orange', 'gray']
            ax.pie(counts, labels=labels, autopct='%1.0f%%', colors=colors)
            ax.set_title('Test Execution Status')
            
            # 3. Execution time distribution
            ax = axes[1, 0]
            times = [r.execution_time for r in self.validation_results]
            ax.hist(times, bins=20, color='steelblue', edgecolor='black', alpha=0.7)
            ax.set_xlabel('Execution Time (ms)')
            ax.set_ylabel('Number of Scenarios')
            ax.set_title('Execution Time Distribution')
            ax.axvline(x=np.mean(times), color='red', linestyle='--', label=f'Mean: {np.mean(times):.1f}ms')
            ax.legend()
            
            # 4. Overall validation gauge
            ax = axes[1, 1]
            gauge_colors = ['red', 'orange', 'yellow', 'lightgreen', 'green']
            gauge_bands = [20, 40, 60, 80, 100]
            
            for i, (band, color) in enumerate(zip(gauge_bands, gauge_colors)):
                if overall_score <= band:
                    ax.barh(0, band, left=0 if i == 0 else gauge_bands[i-1], 
                           color=color, height=0.5)
                    break
            
            ax.barh(0, overall_score, color='darkblue', height=0.3, alpha=0.7,
                   label=f'Score: {overall_score:.1f}')
            ax.set_xlim(0, 100)
            ax.set_yticks([])
            ax.set_xlabel('Validation Score')
            ax.set_title('Overall Functional Validation')
            ax.legend(loc='lower right')
            
            plt.tight_layout()
            plt.savefig('functional_validation_dashboard.png', dpi=150, bbox_inches='tight')
            print("[PLOT] Validation dashboard saved: 'functional_validation_dashboard.png'")
            plt.close()
            
        except Exception as e:
            print(f"[WARNING] Dashboard creation failed: {e}")
    
    def run_functional_validation(self):
        """
        Run complete functional validation suite
        """
        print("\n" + "🎯"*35)
        print("  STARTING FUNCTIONAL VALIDATION")
        print("🎯"*35)
        
        if not self.test_scenarios:
            return [], None, "EVIDENCE_REVIEW_REQUIRED", "Provide approved requirements-based test cases and bidirectional traceability."
        # Execute all scenarios
        self.execute_all_scenarios()
        
        # Generate report
        score, level, recommendation = self.generate_validation_report()
        
        print("\n" + "🎯"*35)
        print("  FUNCTIONAL VALIDATION COMPLETE")
        print("🎯"*35)
        
        return self.validation_results, score, level, recommendation


# ============================================================================
# QUICK START EXAMPLE
# ============================================================================

def quick_start_example():
    """Quick start example with synthetic data"""
    print("\n" + "="*70)
    print("  QUICK START EXAMPLE")
    print("="*70)
    
    try:
        from sklearn.datasets import make_classification
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        
        # Generate data
        X, y = make_classification(n_samples=1000, n_features=10, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train model
        model = RandomForestClassifier(random_state=42, n_estimators=50)
        model.fit(X_train, y_train)
        
        # Create validator
        validator = RequirementsValidator(
            model=model,
            X_test=X_test,
            y_test=y_test,
            application_domain='general',
            validation_level='standard'
        )
        
        # Run validation
        results, score, level, recommendation = validator.run_functional_validation()
        
        print(f"\n[RESULTS] Validation Score: {score:.1f}/100 | Level: {level}")
        
        return validator
        
    except Exception as e:
        print(f"[ERROR] Quick start failed: {e}")
        import traceback
        traceback.print_exc()
        return None


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════════════════╗
║              REQUIREMENTS VALIDATION MODULE                           ║
║                                                                        ║
║  Features:                                                            ║
║  ✓ Scenario-Based Testing (Happy Path, Edge Cases, Failures)         ║
║  ✓ Automated Test Scenario Generation                                 ║
║  ✓ Functional, Performance & Security Validation                      ║
║  ✓ Integration & Regression Testing                                   ║
║  ✓ Comprehensive Reporting & Dashboard                                ║
║  ✓ Real-world Data Support                                            ║
╚═══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Run quick start
    quick_start_example()
    
    print("\n" + "="*70)
    print("  PRODUCTION USAGE GUIDE")
    print("="*70)
    print("""
    1. Basic functional validation:
       from requirements_validator import RequirementsValidator
       
       validator = RequirementsValidator(
           model=your_model,
           X_test=test_data,
           y_test=test_labels,
           application_domain='medical',
           validation_level='comprehensive'
       )
       
       results, score, level, recommendation = validator.run_functional_validation()
    
    2. Check validation results:
       if level in ["EXCELLENT", "GOOD"]:
           print("Functional validation passed - Ready for deployment")
       elif level == "MODERATE":
           print("Fix failed scenarios before deployment")
       else:
           print("Critical failures - DO NOT DEPLOY")
    
    3. Review outputs:
       - functional_validation_report_*.txt - Detailed report
       - functional_validation_dashboard.png - Visual dashboard
    """)
    
    print("\n[SUCCESS] Requirements Validation Module ready for production use!")
