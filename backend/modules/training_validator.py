"""
================================================================================
TRAINING PROCESS VALIDATION MODULE
================================================================================
Validates the quality of a *pretrained* model by running inference-only checks.
The uploaded model is never retrained — only prediction is used.

Checks performed:
  - Model fitness verification (is the model actually fitted?)
  - Prediction capability (predict / predict_proba)
  - Feature compatibility (does the dataset match the model's expected input?)
  - Inference latency
  - Overall performance metrics (accuracy, F1, precision, recall)
  - Minority class performance
  - Prediction confidence & calibration
  - Overfitting indicators (train vs test gap using the pretrained model)
  - Prediction stability / determinism
  - Suspicious performance detection (possible data leakage)

Performance target: < 10 seconds for ~300 000-row datasets.
"""

import numpy as np
import pandas as pd
import time
import warnings
from datetime import datetime
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report, roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

__all__ = ['RealWorldTrainingValidator']


class RealWorldTrainingValidator:
    """
    Inference-only validator for pretrained models.

    Evaluates model quality without ever calling model.fit().
    """

    def __init__(self, data_path=None, target_column=None, model=None,
                 model_path=None, test_size=0.2):
        self.test_size = test_size
        self.anomalies = []
        self.results = {}
        self.model = model

        print("=" * 70)
        print("  TRAINING PROCESS VALIDATION MODULE (inference-only)")
        print("=" * 70)

        # ── Load model ────────────────────────────────────────────────────
        if self.model is None and model_path:
            self.model = self._load_model(model_path)
        elif self.model is None:
            # Fallback: create a tiny dummy model so the module never crashes,
            # but flag it as a critical anomaly.
            self._create_dummy_model()

        # ── Load dataset ──────────────────────────────────────────────────
        if data_path is not None:
            try:
                self.df = pd.read_csv(data_path)
                self.data_path = data_path
                self.target_column = target_column or self.df.columns[-1]
                print(f"\n[OK] Dataset: {data_path}")
                print(f"[DATA] Shape: {self.df.shape}")
            except Exception as e:
                print(f"\n[WARNING] Could not load '{data_path}': {e}")
                self._create_fallback_demo_data()
        else:
            print("\n[WARNING] No data path provided. Creating demo data.")
            self._create_fallback_demo_data()

        self._prepare_data()

    # ── Model loading ─────────────────────────────────────────────────────

    @staticmethod
    def _load_model(model_path):
        """Load a pretrained model from disk."""
        import joblib
        try:
            model = joblib.load(model_path)
            print(f"[LOAD] Model loaded: {model_path}")
            return model
        except Exception as e:
            print(f"[ERROR] Failed to load model: {e}")
            return None

    def _create_dummy_model(self):
        """Create a minimal fitted model so downstream checks don't crash."""
        from sklearn.ensemble import RandomForestClassifier
        m = RandomForestClassifier(n_estimators=10, random_state=42)
        m.fit([[0, 1], [1, 0]], [0, 1])
        self.model = m
        self.anomalies.append({
            'check': 'Model Loading',
            'severity': 'HIGH',
            'message': 'No pretrained model provided — using a dummy model',
            'recommendation': 'Upload a real pretrained model file',
        })

    # ── Demo data fallback ────────────────────────────────────────────────

    def _create_fallback_demo_data(self):
        """Create synthetic imbalanced demo data when no real data is provided."""
        np.random.seed(42)
        X0 = np.random.normal(0, 1.5, (800, 2))
        X1 = np.random.normal(1.5, 1.5, (200, 2))
        X = np.vstack([X0, X1])
        y = np.hstack([np.zeros(800), np.ones(200)])
        noise_idx = np.random.choice(len(y), size=int(0.05 * len(y)), replace=False)
        y[noise_idx] = 1 - y[noise_idx]

        self.df = pd.DataFrame(X, columns=['feature1', 'feature2'])
        self.df['target'] = y
        self.data_path = 'demo_data (synthetic)'
        self.target_column = 'target'
        print(f"[DEMO] Created synthetic dataset: {self.df.shape}")

    # ── Data preparation (NO scaler fitting) ──────────────────────────────

    def _prepare_data(self):
        """Prepare features & labels. Never fits a new scaler."""
        self.X = self.df.drop(columns=[self.target_column])
        self.y = self.df[self.target_column]

        # Class distribution
        self.class_distribution = self.y.value_counts()
        self.imbalance_ratio = (
            self.class_distribution.min() / self.class_distribution.max()
        )

        print(f"\n[DISTRIBUTION] Class Distribution:")
        for cls, count in self.class_distribution.items():
            pct = (count / len(self.y)) * 100
            print(f"   Class {cls}: {count} ({pct:.1f}%)")
        print(f"   Imbalance Ratio: {self.imbalance_ratio:.3f}")

        if self.imbalance_ratio < 0.2:
            self.anomalies.append({
                'check': 'Data Imbalance',
                'severity': 'HIGH',
                'message': f'Severe class imbalance (ratio={self.imbalance_ratio:.3f})',
                'recommendation': 'Use SMOTE, class weights, or collect more minority class data',
            })

        # Encode categoricals so the model can run inference
        self.categorical_cols = self.X.select_dtypes(include=['object']).columns
        for col in self.categorical_cols:
            self.X[col] = LabelEncoder().fit_transform(self.X[col])

        if self.y.dtype == 'object':
            self.y = LabelEncoder().fit_transform(self.y)
            self.class_names = [str(c) for c in sorted(set(self.y))]
        else:
            self.class_names = [str(c) for c in sorted(self.y.unique())]

        # Stratified split for train/test evaluation
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=self.test_size,
            random_state=42, stratify=self.y,
        )

        print(f"[SPLIT] Train: {len(self.X_train)} | Test: {len(self.X_test)}")

    # =====================================================================
    #  VALIDATION CHECKS — inference only, no model.fit()
    # =====================================================================

    def check_model_fitness(self):
        """Verify the uploaded model is fitted and can produce predictions."""
        print("\n" + "=" * 70)
        print("  CHECK: MODEL FITNESS")
        print("=" * 70)

        # 1. Can the model predict at all?
        try:
            sample = self.X_test.iloc[:1]
            pred = self.model.predict(sample)
            print(f"   [PASS] model.predict() works (sample prediction: {pred})")
        except Exception as e:
            self.anomalies.append({
                'check': 'Model Fitness',
                'severity': 'HIGH',
                'message': f'Model cannot produce predictions: {e}',
                'recommendation': 'Ensure the model is fitted before uploading',
            })
            print(f"   [FAIL] model.predict() failed: {e}")
            return False

        # 2. Does it expose predict_proba?
        has_proba = hasattr(self.model, 'predict_proba')
        self.results['has_predict_proba'] = has_proba
        print(f"   [INFO] predict_proba available: {has_proba}")

        # 3. Feature count compatibility
        try:
            expected = getattr(self.model, 'n_features_in_', None)
            actual = self.X_test.shape[1]
            if expected is not None and expected != actual:
                self.anomalies.append({
                    'check': 'Feature Compatibility',
                    'severity': 'HIGH',
                    'message': f'Model expects {expected} features but dataset has {actual}',
                    'recommendation': 'Ensure the dataset matches the model\'s training schema',
                })
                print(f"   [FAIL] Feature mismatch: model expects {expected}, got {actual}")
            elif expected is not None:
                print(f"   [PASS] Feature count matches ({actual})")
        except Exception:
            pass

        return True

    def check_minority_class_performance(self):
        """Evaluate the pretrained model's performance on minority classes."""
        print("\n" + "=" * 70)
        print("  CHECK: MINORITY CLASS PERFORMANCE")
        print("=" * 70)

        # Inference only — no fit()
        try:
            y_pred = self.model.predict(self.X_test)
        except Exception as e:
            print(f"   [ERROR] Prediction failed: {e}")
            return {}

        report = classification_report(
            self.y_test, y_pred,
            target_names=self.class_names,
            output_dict=True,
            zero_division=0,
        )

        minority_performance = {}
        avg_support = len(self.y_test) / len(self.class_names)

        for class_name in self.class_names:
            support = report[class_name]['support']
            if support < avg_support:
                f1 = report[class_name]['f1-score']
                recall = report[class_name]['recall']
                minority_performance[class_name] = {
                    'f1': f1, 'recall': recall, 'support': support,
                }
                print(f"\n   Minority class '{class_name}':")
                print(f"      F1={f1:.3f}  Recall={recall:.3f}  Support={support}")

                if recall < 0.6:
                    self.anomalies.append({
                        'check': 'Minority Class Performance',
                        'severity': 'HIGH',
                        'message': f'Minority class "{class_name}" has poor recall ({recall:.2f})',
                        'recommendation': 'The training process should use SMOTE, class weights, or more minority samples',
                    })
                elif recall < 0.75:
                    self.anomalies.append({
                        'check': 'Minority Class Performance',
                        'severity': 'MEDIUM',
                        'message': f'Minority class "{class_name}" has moderate recall ({recall:.2f})',
                        'recommendation': 'Consider balancing techniques during training',
                    })

        self.results['minority_performance'] = minority_performance
        return minority_performance

    def check_realistic_overfitting(self):
        """Detect overfitting by comparing pretrained model's train vs test performance."""
        print("\n" + "=" * 70)
        print("  CHECK: OVERFITTING DETECTION")
        print("=" * 70)

        # Inference only — no fit()
        try:
            train_pred = self.model.predict(self.X_train)
            test_pred = self.model.predict(self.X_test)
        except Exception as e:
            print(f"   [ERROR] Prediction failed: {e}")
            return 0

        train_acc = accuracy_score(self.y_train, train_pred)
        test_acc = accuracy_score(self.y_test, test_pred)
        train_f1 = f1_score(self.y_train, train_pred, average='weighted')
        test_f1 = f1_score(self.y_test, test_pred, average='weighted')

        acc_gap = train_acc - test_acc
        f1_gap = train_f1 - test_f1

        self.results['train_accuracy'] = train_acc
        self.results['test_accuracy'] = test_acc
        self.results['accuracy_gap'] = acc_gap
        self.results['train_f1'] = train_f1
        self.results['test_f1'] = test_f1

        print(f"\n   Train Acc: {train_acc*100:.2f}%  |  Test Acc: {test_acc*100:.2f}%")
        print(f"   Acc gap:  {acc_gap*100:.2f}%   |  F1 gap:  {f1_gap*100:.2f}%")

        if acc_gap > 0.12:
            self.anomalies.append({
                'check': 'Overfitting',
                'severity': 'HIGH',
                'message': f'Model overfits (gap={acc_gap*100:.1f}%)',
                'recommendation': 'Reduce model complexity, add regularization, or increase data',
            })
            print("   [FAIL] Significant overfitting")
        elif acc_gap > 0.06:
            self.anomalies.append({
                'check': 'Overfitting',
                'severity': 'MEDIUM',
                'message': f'Mild overfitting detected (gap={acc_gap*100:.1f}%)',
                'recommendation': 'Consider early stopping or cross-validation during training',
            })
            print("   [CAUTION] Mild overfitting")
        else:
            print("   [PASS] No significant overfitting")

        # Suspicious accuracy on imbalanced data
        if test_acc > 0.98 and self.imbalance_ratio < 0.3:
            self.anomalies.append({
                'check': 'Suspicious Performance',
                'severity': 'HIGH',
                'message': f'Suspiciously high accuracy ({test_acc*100:.1f}%) on imbalanced data',
                'recommendation': 'Check for data leakage or overly simplistic test set',
            })
            print("   [WARNING] Suspiciously high accuracy on imbalanced data!")

        return acc_gap

    def check_prediction_stability(self, n_runs=3):
        """Check that the model produces deterministic predictions.

        Replaces cross_val_score — no retraining involved.
        """
        print("\n" + "=" * 70)
        print("  CHECK: PREDICTION STABILITY & CONFIDENCE")
        print("=" * 70)

        # Use a manageable subset for repeated inference (cap at 10 000 rows)
        sample_size = min(len(self.X_test), 10_000)
        X_sample = self.X_test.iloc[:sample_size]

        # ── Determinism check ─────────────────────────────────────────────
        try:
            preds = [self.model.predict(X_sample) for _ in range(n_runs)]
            all_identical = all(np.array_equal(preds[0], p) for p in preds[1:])
        except Exception as e:
            print(f"   [ERROR] Stability check failed: {e}")
            self.results['prediction_stable'] = False
            return 0, 0

        self.results['prediction_stable'] = all_identical
        if all_identical:
            print(f"   [PASS] Predictions are deterministic ({n_runs} runs)")
        else:
            self.anomalies.append({
                'check': 'Prediction Stability',
                'severity': 'MEDIUM',
                'message': 'Model produces non-deterministic predictions',
                'recommendation': 'Set random_state or seed for reproducibility',
            })
            print(f"   [CAUTION] Non-deterministic predictions")

        # ── Confidence statistics (if predict_proba available) ────────────
        if hasattr(self.model, 'predict_proba'):
            try:
                probas = self.model.predict_proba(X_sample)
                max_conf = probas.max(axis=1)
                mean_conf = float(np.mean(max_conf))
                std_conf = float(np.std(max_conf))
                low_conf_pct = float(np.mean(max_conf < 0.6)) * 100

                self.results['mean_confidence'] = mean_conf
                self.results['confidence_std'] = std_conf
                self.results['low_confidence_pct'] = low_conf_pct

                print(f"   Mean confidence: {mean_conf:.3f}  (std {std_conf:.3f})")
                print(f"   Low-confidence predictions (<60%): {low_conf_pct:.1f}%")

                if low_conf_pct > 30:
                    self.anomalies.append({
                        'check': 'Prediction Confidence',
                        'severity': 'MEDIUM',
                        'message': f'{low_conf_pct:.0f}% of predictions have low confidence',
                        'recommendation': 'Model may need better features or more training data',
                    })
            except Exception:
                pass

        # ── Inference latency ─────────────────────────────────────────────
        try:
            t0 = time.perf_counter()
            self.model.predict(X_sample)
            latency = time.perf_counter() - t0
            per_sample_ms = (latency / sample_size) * 1000

            self.results['inference_latency_s'] = latency
            self.results['per_sample_latency_ms'] = per_sample_ms

            print(f"   Inference latency: {latency:.3f}s total, {per_sample_ms:.3f}ms/sample")

            if per_sample_ms > 10:
                self.anomalies.append({
                    'check': 'Inference Latency',
                    'severity': 'MEDIUM',
                    'message': f'Slow inference ({per_sample_ms:.1f}ms per sample)',
                    'recommendation': 'Consider model optimization or simpler architecture',
                })
        except Exception:
            pass

        return self.results.get('mean_confidence', 0), self.results.get('confidence_std', 0)

    def check_overall_metrics(self):
        """Compute standard classification metrics using the pretrained model."""
        print("\n" + "=" * 70)
        print("  CHECK: OVERALL CLASSIFICATION METRICS")
        print("=" * 70)

        try:
            y_pred = self.model.predict(self.X_test)
        except Exception as e:
            print(f"   [ERROR] Prediction failed: {e}")
            return

        acc = accuracy_score(self.y_test, y_pred)
        prec = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0)

        self.results['accuracy'] = acc
        self.results['precision'] = prec
        self.results['recall'] = rec
        self.results['f1'] = f1

        print(f"   Accuracy:  {acc*100:.2f}%")
        print(f"   Precision: {prec*100:.2f}%")
        print(f"   Recall:    {rec*100:.2f}%")
        print(f"   F1-Score:  {f1*100:.2f}%")

        # ROC-AUC for binary classification
        unique_classes = np.unique(self.y_test)
        if len(unique_classes) == 2 and hasattr(self.model, 'predict_proba'):
            try:
                y_prob = self.model.predict_proba(self.X_test)[:, 1]
                auc = roc_auc_score(self.y_test, y_prob)
                self.results['roc_auc'] = auc
                print(f"   ROC-AUC:   {auc:.4f}")
            except Exception:
                pass

        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        self.results['confusion_matrix'] = cm.tolist()
        print(f"\n   Confusion Matrix:\n{cm}")

        # Flag poor overall performance
        if f1 < 0.5:
            self.anomalies.append({
                'check': 'Overall Performance',
                'severity': 'HIGH',
                'message': f'Very poor F1 score ({f1:.2f})',
                'recommendation': 'Model needs retraining with better data or architecture',
            })
        elif f1 < 0.7:
            self.anomalies.append({
                'check': 'Overall Performance',
                'severity': 'MEDIUM',
                'message': f'Below-average F1 score ({f1:.2f})',
                'recommendation': 'Consider feature engineering or hyperparameter tuning',
            })

    # =====================================================================
    #  REPORT GENERATION
    # =====================================================================

    def generate_real_world_report(self):
        """Generate deployment-readiness assessment."""
        print("\n" + "=" * 70)
        print("  DEPLOYMENT ASSESSMENT")
        print("=" * 70)

        high = sum(1 for a in self.anomalies if a['severity'] == 'HIGH')
        medium = sum(1 for a in self.anomalies if a['severity'] == 'MEDIUM')

        test_acc = self.results.get('test_accuracy', 0)
        f1_val = self.results.get('f1', 0)

        print(f"\n   Test Accuracy: {test_acc*100:.2f}%")
        print(f"   F1-Score: {f1_val*100:.2f}%")
        print(f"   High Severity Issues: {high}")
        print(f"   Medium Severity Issues: {medium}")

        if high > 0:
            recommendation = "DO NOT DEPLOY"
            reason = f"Critical issues detected ({high} HIGH severity)"
            action = "Must resolve all HIGH severity issues before deployment"
        elif medium > 2:
            recommendation = "DEPLOY WITH CAUTION"
            reason = f"Multiple moderate issues ({medium})"
            action = "Implement monitoring and have rollback plan ready"
        elif medium > 0:
            recommendation = "CAN DEPLOY - WITH MONITORING"
            reason = "Minor issues detected"
            action = "Deploy with enhanced monitoring"
        else:
            recommendation = "READY FOR DEPLOYMENT"
            reason = "No critical or moderate issues detected"
            action = "Proceed with standard deployment"

        print(f"\n   Verdict: {recommendation}")
        print(f"   Reason: {reason}")
        print(f"   Action: {action}")

        self._save_deployment_report(recommendation, reason, action)
        return recommendation

    def _save_deployment_report(self, recommendation, reason, action):
        """Save deployment report to disk."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"deployment_assessment_{timestamp}.txt"
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                f.write("=" * 70 + "\n")
                f.write("TRAINING PROCESS VALIDATION REPORT (inference-only)\n")
                f.write(f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}\n")
                f.write(f"Dataset: {self.data_path}\n")
                f.write("=" * 70 + "\n\n")

                f.write(f"VERDICT: {recommendation}\n")
                f.write(f"  Reason: {reason}\n")
                f.write(f"  Action: {action}\n\n")

                f.write("METRICS:\n")
                for key in ('test_accuracy', 'train_accuracy', 'accuracy_gap',
                            'f1', 'precision', 'recall', 'roc_auc',
                            'mean_confidence', 'inference_latency_s'):
                    val = self.results.get(key)
                    if val is not None:
                        if key.endswith('_s'):
                            f.write(f"  {key}: {val:.3f}s\n")
                        else:
                            f.write(f"  {key}: {val*100:.2f}%\n")

                if self.anomalies:
                    f.write("\nISSUES DETECTED:\n")
                    for a in self.anomalies:
                        f.write(f"\n  [{a['severity']}] {a['check']}\n")
                        f.write(f"    {a['message']}\n")
                        f.write(f"    Recommendation: {a['recommendation']}\n")

            print(f"\n[SAVED] Report: '{filename}'")
        except Exception as e:
            print(f"[WARNING] Could not save report: {e}")

    # =====================================================================
    #  ENTRY POINT
    # =====================================================================

    def run_full_validation(self):
        """Run all inference-only validation checks."""
        print("\n" + "=" * 35)
        print("  STARTING VALIDATION (inference-only)")
        print("=" * 35)

        t0 = time.perf_counter()

        self.check_model_fitness()
        self.check_overall_metrics()
        self.check_minority_class_performance()
        self.check_realistic_overfitting()
        self.check_prediction_stability()

        recommendation = self.generate_real_world_report()

        elapsed = time.perf_counter() - t0
        self.results['total_validation_time_s'] = elapsed

        print(f"\n  VALIDATION COMPLETE  ({elapsed:.1f}s)")
        print("=" * 35)

        return self.results, self.anomalies, recommendation
