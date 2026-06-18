"""
================================================================================
REAL-WORLD TRAINING VALIDATION MODULE - IDLE COMPATIBLE
================================================================================
Fixed for Python IDLE compatibility
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
import sys

# Fix for IDLE - check if running in IDLE
try:
    if sys.stdout.buffer:
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
except AttributeError:
    # In IDLE, just continue without encoding change
    pass

warnings.filterwarnings('ignore')

__all__ = ['RealWorldTrainingValidator']

class RealWorldTrainingValidator:
    """
    Enhanced validator for real-world datasets with realistic problem detection
    """
    
    def __init__(self, data_path=None, target_column=None, model=None, test_size=0.2):
        self.test_size = test_size
        self.anomalies = []
        self.results = {}
        
        print("="*70)
        print("  REAL-WORLD TRAINING VALIDATION MODULE")
        print("="*70)
        
        # Load data with graceful fallback to demo data
        if data_path is not None:
            try:
                self.df = pd.read_csv(data_path)
                self.data_path = data_path
                self.target_column = target_column or self.df.columns[-1]
                print(f"\n[OK] Dataset: {data_path}")
                print(f"[DATA] Shape: {self.df.shape}")
            except Exception as e:
                print(f"\n[WARNING] Could not load '{data_path}': {e}")
                print("[WARNING] Creating demo data instead.")
                self._create_fallback_demo_data()
        else:
            print("\n[WARNING] No data path provided. Creating demo data.")
            self._create_fallback_demo_data()
        
        self._prepare_data()
        
        if model is None:
            self.model = RandomForestClassifier(random_state=42, n_estimators=100)
        else:
            self.model = model
    
    def _create_fallback_demo_data(self):
        """Create synthetic imbalanced demo data when no real data is provided"""
        np.random.seed(42)
        
        # Class 0: 800 samples (majority) with noise
        X0 = np.random.normal(0, 1.5, (800, 2))
        y0 = np.zeros(800)
        
        # Class 1: 200 samples (minority) overlapping with class 0
        X1 = np.random.normal(1.5, 1.5, (200, 2))
        y1 = np.ones(200)
        
        X = np.vstack([X0, X1])
        y = np.hstack([y0, y1])
        
        # Add 5% label noise
        noise_idx = np.random.choice(len(y), size=int(0.05 * len(y)), replace=False)
        y[noise_idx] = 1 - y[noise_idx]
        
        self.df = pd.DataFrame(X, columns=['feature1', 'feature2'])
        self.df['target'] = y
        self.data_path = 'demo_data (synthetic)'
        self.target_column = 'target'
        
        print(f"[DEMO] Created synthetic imbalanced dataset:")
        print(f"   Shape: {self.df.shape}")
        print(f"   Overlapping distributions, 5% label noise, 80/20 class split")
    
    def _prepare_data(self):
        """Enhanced data preparation with imbalance detection"""
        self.X = self.df.drop(columns=[self.target_column])
        self.y = self.df[self.target_column]
        
        # Check for data imbalance FIRST
        self.class_distribution = self.y.value_counts()
        self.imbalance_ratio = self.class_distribution.min() / self.class_distribution.max()
        
        print(f"\n[DISTRIBUTION] Class Distribution:")
        for cls, count in self.class_distribution.items():
            percentage = (count/len(self.y))*100
            print(f"   Class {cls}: {count} samples ({percentage:.1f}%)")
        print(f"   Imbalance Ratio: {self.imbalance_ratio:.3f}")
        
        # Warn about severe imbalance
        if self.imbalance_ratio < 0.2:
            self.anomalies.append({
                'check': 'Data Imbalance',
                'severity': 'HIGH',
                'message': f'Severe class imbalance (ratio={self.imbalance_ratio:.3f})',
                'recommendation': 'Use SMOTE, class weights, or collect more minority class data'
            })
            print(f"\n[WARNING] Severe class imbalance detected!")
        
        # Handle categorical features
        self.categorical_cols = self.X.select_dtypes(include=['object']).columns
        self.numerical_cols = self.X.select_dtypes(include=[np.number]).columns
        
        for col in self.categorical_cols:
            self.X[col] = LabelEncoder().fit_transform(self.X[col])
        
        # Handle categorical target
        if self.y.dtype == 'object':
            self.y_original = self.y.copy()
            self.y = LabelEncoder().fit_transform(self.y)
            self.class_names = [str(c) for c in self.y_original.unique()]
        else:
            self.class_names = [str(c) for c in sorted(self.y.unique())]
        
        # Scale features
        if len(self.numerical_cols) > 0:
            self.scaler = StandardScaler()
            self.X[self.numerical_cols] = self.scaler.fit_transform(self.X[self.numerical_cols])
        
        # Split with stratification to maintain class balance
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=self.test_size, random_state=42, stratify=self.y
        )
        
        print(f"\n[SPLIT] Training: {len(self.X_train)} samples")
        print(f"[SPLIT] Testing: {len(self.X_test)} samples")
    
    def check_minority_class_performance(self):
        """
        CRITICAL CHECK: How well does the model perform on minority classes?
        This is often where real-world models fail!
        """
        print("\n" + "="*70)
        print("  CHECK: MINORITY CLASS PERFORMANCE")
        print("="*70)
        
        self.model.fit(self.X_train, self.y_train)
        y_pred = self.model.predict(self.X_test)
        
        # Get per-class metrics
        report = classification_report(self.y_test, y_pred, 
                                       target_names=self.class_names, 
                                       output_dict=True,
                                       zero_division=0)
        
        minority_performance = {}
        for class_name in self.class_names:
            class_idx = list(self.class_names).index(class_name)
            class_support = report[class_name]['support']
            
            # This class is minority if it has few samples
            is_minority = class_support < (len(self.y_test) / len(self.class_names))
            
            if is_minority:
                f1 = report[class_name]['f1-score']
                recall = report[class_name]['recall']
                minority_performance[class_name] = {
                    'f1': f1,
                    'recall': recall,
                    'support': class_support
                }
                print(f"\n   Minority Class '{class_name}':")
                print(f"      F1-Score: {f1:.3f}")
                print(f"      Recall: {recall:.3f}")
                print(f"      Support: {class_support} samples")
                
                # Detection logic for poor minority performance
                if recall < 0.6:
                    self.anomalies.append({
                        'check': 'Minority Class Performance',
                        'severity': 'HIGH',
                        'message': f'Minority class "{class_name}" has poor recall ({recall:.2f})',
                        'recommendation': 'Apply SMOTE, use class weights, or collect more samples'
                    })
                    print(f"      [FAIL] Poor performance on minority class!")
                elif recall < 0.75:
                    self.anomalies.append({
                        'check': 'Minority Class Performance',
                        'severity': 'MEDIUM',
                        'message': f'Minority class "{class_name}" has moderate recall ({recall:.2f})',
                        'recommendation': 'Consider balancing techniques'
                    })
                    print(f"      [CAUTION] Moderate performance on minority class")
                else:
                    print(f"      [PASS] Good performance on minority class")
        
        self.results['minority_performance'] = minority_performance
        return minority_performance
    
    def check_realistic_overfitting(self):
        """
        More nuanced overfitting detection for real-world data
        """
        print("\n" + "="*70)
        print("  CHECK: REALISTIC OVERFITTING DETECTION")
        print("="*70)
        
        self.model.fit(self.X_train, self.y_train)
        
        train_pred = self.model.predict(self.X_train)
        test_pred = self.model.predict(self.X_test)
        
        train_acc = accuracy_score(self.y_train, train_pred)
        test_acc = accuracy_score(self.y_test, test_pred)
        
        # Also check F1 scores (more robust for imbalanced data)
        train_f1 = f1_score(self.y_train, train_pred, average='weighted')
        test_f1 = f1_score(self.y_test, test_pred, average='weighted')
        
        acc_gap = train_acc - test_acc
        f1_gap = train_f1 - test_f1
        
        self.results['train_accuracy'] = train_acc
        self.results['test_accuracy'] = test_acc
        self.results['accuracy_gap'] = acc_gap
        
        print(f"\n[PERFORMANCE]")
        print(f"   Train Accuracy: {train_acc*100:.2f}%")
        print(f"   Test Accuracy: {test_acc*100:.2f}%")
        print(f"   Accuracy Gap: {acc_gap*100:.2f}%")
        print(f"   F1 Gap: {f1_gap*100:.2f}%")
        
        # Realistic thresholds
        if acc_gap > 0.12:  # Slightly lower threshold for real data
            self.anomalies.append({
                'check': 'Overfitting',
                'severity': 'HIGH',
                'message': f'Model overfits (gap={acc_gap*100:.1f}%)',
                'recommendation': 'Reduce model complexity, add regularization, or increase data'
            })
            print(f"\n[DETECTED] Significant overfitting!")
        elif acc_gap > 0.06:
            self.anomalies.append({
                'check': 'Overfitting',
                'severity': 'MEDIUM',
                'message': f'Mild overfitting detected (gap={acc_gap*100:.1f}%)',
                'recommendation': 'Consider early stopping or cross-validation'
            })
            print(f"\n[CAUTION] Mild overfitting detected")
        else:
            print(f"\n[PASS] No significant overfitting")
        
        # Special check: If test accuracy is suspiciously high (>98%)
        if test_acc > 0.98 and self.imbalance_ratio < 0.3:
            self.anomalies.append({
                'check': 'Suspicious Performance',
                'severity': 'HIGH',
                'message': f'Suspiciously high accuracy ({test_acc*100:.1f}%) on imbalanced data',
                'recommendation': 'Check for data leakage or overly simplistic test set'
            })
            print(f"\n[WARNING] Suspiciously high accuracy on imbalanced data!")
            print(f"   This might indicate data leakage or unrealistic test conditions")
        
        return acc_gap
    
    def check_cross_validation_stability(self, k=5):
        """
        Enhanced cross-validation with imbalance awareness
        """
        print("\n" + "="*70)
        print(f"  CHECK: {k}-FOLD CROSS-VALIDATION STABILITY")
        print("="*70)
        
        # Use stratified K-fold for imbalanced data
        cv_scores = cross_val_score(self.model, self.X_train, self.y_train, 
                                   cv=StratifiedKFold(n_splits=k, shuffle=True, random_state=42),
                                   scoring='accuracy')
        
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()
        
        self.results['cv_mean'] = cv_mean
        self.results['cv_std'] = cv_std
        
        print(f"\n[CROSS-VALIDATION]")
        print(f"   Scores: {[f'{s:.3f}' for s in cv_scores]}")
        print(f"   Mean: {cv_mean*100:.2f}%")
        print(f"   Std: {cv_std*100:.2f}%")
        
        if cv_std > 0.05:
            self.anomalies.append({
                'check': 'Cross-validation Stability',
                'severity': 'HIGH',
                'message': f'Model unstable across folds (std={cv_std*100:.1f}%)',
                'recommendation': 'Increase training data or simplify model'
            })
            print(f"\n[DETECTED] Model is unstable!")
        elif cv_mean < 0.7:
            self.anomalies.append({
                'check': 'Cross-validation Performance',
                'severity': 'HIGH',
                'message': f'Poor cross-validation performance ({cv_mean*100:.1f}%)',
                'recommendation': 'Feature engineering or different model needed'
            })
            print(f"\n[DETECTED] Poor cross-validation performance!")
        else:
            print(f"\n[PASS] Model is stable")
        
        return cv_mean, cv_std
    
    def generate_real_world_report(self):
        """
        Generate report tailored for real-world deployment decisions
        """
        print("\n" + "="*70)
        print("  REAL-WORLD DEPLOYMENT ASSESSMENT")
        print("="*70)
        
        # Count anomalies by severity
        high_severity = sum(1 for a in self.anomalies if a['severity'] == 'HIGH')
        medium_severity = sum(1 for a in self.anomalies if a['severity'] == 'MEDIUM')
        
        print(f"\n[ASSESSMENT SUMMARY]")
        print(f"   Dataset Imbalance Ratio: {self.imbalance_ratio:.3f}")
        print(f"   Test Accuracy: {self.results.get('test_accuracy', 0)*100:.2f}%")
        print(f"   Cross-validation Score: {self.results.get('cv_mean', 0)*100:.2f}%")
        print(f"   High Severity Issues: {high_severity}")
        print(f"   Medium Severity Issues: {medium_severity}")
        
        # Deployment recommendation
        print("\n" + "="*70)
        print("  DEPLOYMENT RECOMMENDATION")
        print("="*70)
        
        if high_severity > 0:
            recommendation = "DO NOT DEPLOY"
            reason = f"Critical issues detected ({high_severity} HIGH severity)"
            action = "Must resolve all HIGH severity issues before deployment"
            verdict_symbol = "[FAIL]"
        elif medium_severity > 2:
            recommendation = "DEPLOY WITH CAUTION"
            reason = f"Multiple moderate issues ({medium_severity})"
            action = "Implement monitoring and have rollback plan ready"
            verdict_symbol = "[CAUTION]"
        elif medium_severity > 0:
            recommendation = "CAN DEPLOY - WITH MONITORING"
            reason = f"Minor issues detected"
            action = "Deploy with enhanced monitoring for minority classes"
            verdict_symbol = "[WARNING]"
        else:
            recommendation = "READY FOR DEPLOYMENT"
            reason = "No critical or moderate issues detected"
            action = "Proceed with standard deployment"
            verdict_symbol = "[PASS]"
        
        print(f"\n   {verdict_symbol} Verdict: {recommendation}")
        print(f"   Reason: {reason}")
        print(f"   Action: {action}")
        
        # Save detailed report
        self._save_deployment_report(recommendation, reason, action)
        
        return recommendation
    
    def _save_deployment_report(self, recommendation, reason, action):
        """Save deployment-focused report with safe encoding"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"deployment_assessment_{timestamp}.txt"
        
        # Use UTF-8 encoding for file writing
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("REAL-WORLD DEPLOYMENT ASSESSMENT REPORT\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Dataset: {self.data_path}\n")
            f.write("="*70 + "\n\n")
            
            f.write("DEPLOYMENT VERDICT:\n")
            f.write(f"  {recommendation}\n\n")
            f.write(f"  Reason: {reason}\n")
            f.write(f"  Action: {action}\n\n")
            
            f.write("DETAILED METRICS:\n")
            f.write(f"  Imbalance Ratio: {self.imbalance_ratio:.4f}\n")
            f.write(f"  Test Accuracy: {self.results.get('test_accuracy', 0)*100:.2f}%\n")
            f.write(f"  Train Accuracy: {self.results.get('train_accuracy', 0)*100:.2f}%\n")
            f.write(f"  Accuracy Gap: {self.results.get('accuracy_gap', 0)*100:.2f}%\n")
            f.write(f"  CV Mean: {self.results.get('cv_mean', 0)*100:.2f}%\n")
            f.write(f"  CV Std: {self.results.get('cv_std', 0)*100:.2f}%\n\n")
            
            if self.anomalies:
                f.write("ISSUES DETECTED:\n")
                for a in self.anomalies:
                    f.write(f"\n  [{a['severity']}] {a['check']}\n")
                    f.write(f"    Message: {a['message']}\n")
                    f.write(f"    Recommendation: {a['recommendation']}\n")
            
            # Add improvement suggestions
            f.write("\n" + "="*70 + "\n")
            f.write("IMPROVEMENT SUGGESTIONS:\n")
            f.write("="*70 + "\n")
            
            if self.imbalance_ratio < 0.3:
                f.write("1. Address class imbalance:\n")
                f.write("   - Use SMOTE (Synthetic Minority Over-sampling Technique)\n")
                f.write("   - Apply class weights to the model\n")
                f.write("   - Collect more data for minority classes\n")
            
            if self.results.get('accuracy_gap', 0) > 0.12:
                f.write("\n2. Reduce overfitting:\n")
                f.write("   - Reduce model complexity (fewer trees/depth)\n")
                f.write("   - Add regularization parameters\n")
                f.write("   - Increase training data size\n")
                f.write("   - Use early stopping\n")
            
            if self.results.get('test_accuracy', 0) < 0.8:
                f.write("\n3. Improve overall performance:\n")
                f.write("   - Perform feature engineering\n")
                f.write("   - Try different algorithms (XGBoost, Neural Networks)\n")
                f.write("   - Hyperparameter tuning\n")
                f.write("   - Ensemble methods\n")
        
        print(f"\n[SAVED] Deployment report: '{filename}'")
    
    def run_full_validation(self):
        """Run all validation checks"""
        print("\n" + "="*35)
        print("  STARTING REAL-WORLD VALIDATION")
        print("="*35)
        
        self.check_minority_class_performance()
        self.check_realistic_overfitting()
        self.check_cross_validation_stability()
        
        recommendation = self.generate_real_world_report()
        
        print("\n" + "="*35)
        print("  VALIDATION COMPLETE")
        print("="*35)
        
        return self.results, self.anomalies, recommendation


def create_realistic_imbalanced_data():
    """Create a more realistic imbalanced dataset (not perfectly separable)"""
    np.random.seed(42)
    n_samples = 1000
    
    # Class 0: 800 samples (majority) - with noise
    X0 = np.random.normal(0, 1.5, (800, 2))
    y0 = np.zeros(800)
    
    # Class 1: 200 samples (minority) - overlapping with class 0
    X1 = np.random.normal(1.5, 1.5, (200, 2))  # Overlapping distributions
    y1 = np.ones(200)
    
    X = np.vstack([X0, X1])
    y = np.hstack([y0, y1])
    
    # Add label noise (mislabeled samples)
    noise_idx = np.random.choice(len(y), size=int(0.05*len(y)), replace=False)
    y[noise_idx] = 1 - y[noise_idx]
    
    df = pd.DataFrame(X, columns=['feature1', 'feature2'])
    df['target'] = y
    
    df.to_csv('realistic_imbalanced.csv', index=False)
    print("\n[CREATED] Realistic imbalanced dataset:")
    print("   - Overlapping class distributions")
    print("   - 5% label noise")
    print("   - 80/20 class split")
    
    return df


def test_with_perfect_data():
    """Test with perfectly separable data (for comparison)"""
    np.random.seed(42)
    
    # Perfectly separable data
    X0 = np.random.normal(-2, 0.5, (500, 2))
    X1 = np.random.normal(2, 0.5, (500, 2))
    X = np.vstack([X0, X1])
    y = np.array([0]*500 + [1]*500)
    
    df = pd.DataFrame(X, columns=['feature1', 'feature2'])
    df['target'] = y
    df.to_csv('perfect_data.csv', index=False)
    
    print("\n[CREATED] Perfectly separable dataset")
    return df


# ============================================================================
# SIMPLE USAGE EXAMPLES
# ============================================================================

def example_simple():
    """Simple example with your own data"""
    print("\n" + "="*70)
    print("  SIMPLE USAGE EXAMPLE")
    print("="*70)
    print("""
To use this module with your own data:

    from training_validator import RealWorldTrainingValidator
    
    # Create validator
    validator = RealWorldTrainingValidator("your_data.csv", "target_column")
    
    # Run validation
    results, anomalies, recommendation = validator.run_full_validation()
    
    # Check if model is ready for deployment
    if recommendation == "READY FOR DEPLOYMENT":
        print("Model is ready!")
    else:
        print(f"Model not ready: {recommendation}")
    """)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
======================================================================
         REAL-WORLD TRAINING VALIDATION MODULE
======================================================================

This module validates ML models for real-world deployment by checking:
  - Minority class performance
  - Overfitting detection
  - Cross-validation stability
  - Deployment readiness

""")
    
    # Create test datasets
    print("\n[SETUP] Creating test datasets...")
    create_realistic_imbalanced_data()
    test_with_perfect_data()
    
    print("\n" + "="*70)
    print("TEST 1: REALISTIC IMBALANCED DATASET")
    print("="*70)
    
    # Run validation on realistic data
    validator = RealWorldTrainingValidator('realistic_imbalanced.csv', 'target')
    results, anomalies, recommendation = validator.run_full_validation()
    
    print("\n" + "="*70)
    print("TEST 2: PERFECTLY SEPARABLE DATASET (For comparison)")
    print("="*70)
    
    validator2 = RealWorldTrainingValidator('perfect_data.csv', 'target')
    results2, anomalies2, recommendation2 = validator2.run_full_validation()
    
    print("\n" + "="*70)
    print("VALIDATION SUMMARY")
    print("="*70)
    print("\nRealistic Imbalanced Dataset: " + recommendation)
    print("Perfectly Separable Dataset: " + recommendation2)
    
    # Show how to use with custom data
    example_simple()
    
    print("\n[COMPLETE] Training validation module finished successfully!")
