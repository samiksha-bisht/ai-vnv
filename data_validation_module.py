"""
================================================================================
DATA VALIDATION MODULE - PRODUCTION READY
================================================================================
Purpose: Validate quality and quantity of data used for training and testing

Functionality:
1. Data Source Reliability Assessment
2. Labeling Quality Validation
3. Data Cleaning & Preprocessing Validation
4. Data Completeness Assessment
5. Bias Detection & Analysis
6. Data Quality Metrics Generation

Validation Areas:
- Data Completeness (missing values, duplicate detection)
- Data Quality (outliers, consistency, accuracy)
- Data Balance (class distribution, feature distribution)
- Data Bias (demographic, representation, measurement bias)
- Data Provenance (source reliability, traceability)

Usage:
    validator = DataValidator(data_path="dataset.csv", target_column="label")
    report = validator.run_validation()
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
from scipy import stats
from scipy.spatial.distance import jensenshannon
import json
import warnings
import hashlib

warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# ENUMS AND DATA CLASSES
# ============================================================================

class DataQualityLevel(Enum):
    """Data quality levels"""
    EXCELLENT = "Excellent"
    GOOD = "Good"
    FAIR = "Fair"
    POOR = "Poor"
    CRITICAL = "Critical"

class BiasType(Enum):
    """Types of data bias"""
    REPRESENTATION_BIAS = "Representation Bias"
    MEASUREMENT_BIAS = "Measurement Bias"
    HISTORICAL_BIAS = "Historical Bias"
    SAMPLING_BIAS = "Sampling Bias"
    LABELING_BIAS = "Labeling Bias"
    TEMPORAL_BIAS = "Temporal Bias"

@dataclass
class DataSourceInfo:
    """Data source information"""
    name: str
    reliability_score: float  # 0-100
    last_updated: str
    data_volume: int
    completeness: float
    issues: List[str]

@dataclass
class QualityMetric:
    """Data quality metric"""
    name: str
    value: float
    threshold: float
    status: str
    recommendation: str

@dataclass
class BiasAssessment:
    """Bias assessment result"""
    bias_type: BiasType
    severity: str  # High, Medium, Low
    affected_groups: List[str]
    disparity_score: float
    recommendation: str

# ============================================================================
# DATA VALIDATOR CLASS
# ============================================================================

class DataValidator:
    """
    Comprehensive data quality and bias validation
    """
    
    def __init__(self, data_path: str = None, df: pd.DataFrame = None,
                 target_column: str = None, sensitive_columns: List[str] = None,
                 application_domain: str = 'general',
                 validation_depth: str = 'comprehensive'):
        """
        Initialize Data Validator
        
        Parameters:
        -----------
        data_path : str
            Path to dataset CSV file
        df : pd.DataFrame
            Direct DataFrame input
        target_column : str
            Name of target column (for supervised learning)
        sensitive_columns : List[str]
            Columns that may contain sensitive attributes (for bias detection)
        application_domain : str
            'general', 'medical', 'financial', 'automotive'
        validation_depth : str
            'quick', 'standard', 'comprehensive'
        """
        print("="*70)
        print("  DATA VALIDATION MODULE - PRODUCTION READY")
        print("="*70)
        
        # Load data
        if df is not None:
            self.df = df.copy()
            print(f"[LOAD] DataFrame provided: {self.df.shape}")
        elif data_path:
            self.df = pd.read_csv(data_path)
            print(f"[LOAD] Data loaded: {data_path} ({self.df.shape})")
        else:
            print("[WARNING] No data provided. Creating demo data.")
            self._create_demo_data()
        
        self.target_column = target_column
        self.sensitive_columns = sensitive_columns or []
        self.application_domain = application_domain
        self.validation_depth = validation_depth
        
        # Storage for results
        self.quality_metrics = []
        self.bias_assessments = []
        self.data_sources = []
        self.anomalies = []
        
        # Data characteristics
        self.data_characteristics = {}
        
        print(f"\n[INIT] Data Validator ready")
        print(f"[DATA] Rows: {len(self.df)}, Columns: {len(self.df.columns)}")
        print(f"[TARGET] {target_column if target_column else 'None'}")
        print(f"[DOMAIN] {application_domain}")
        print(f"[DEPTH] {validation_depth}")
    
    def _create_demo_data(self):
        """Create demo dataset for testing"""
        np.random.seed(42)
        n_samples = 1000
        
        # Create realistic data with some issues
        data = {
            'age': np.random.normal(45, 15, n_samples).clip(18, 90),
            'income': np.random.lognormal(10, 1, n_samples),
            'gender': np.random.choice(['M', 'F', 'Other'], n_samples, p=[0.48, 0.48, 0.04]),
            'region': np.random.choice(['North', 'South', 'East', 'West'], n_samples),
            'purchase_amount': np.random.gamma(2, 50, n_samples),
            'customer_lifetime_value': np.random.exponential(500, n_samples),
            'target': np.random.randint(0, 2, n_samples)
        }
        
        self.df = pd.DataFrame(data)
        
        # Add some missing values
        for col in ['income', 'purchase_amount']:
            missing_idx = np.random.choice(n_samples, size=int(n_samples * 0.05), replace=False)
            self.df.loc[missing_idx, col] = np.nan
        
        print(f"[DEMO] Created demo dataset: {self.df.shape}")
    
    # ========================================================================
    # DATA SOURCE RELIABILITY ASSESSMENT
    # ========================================================================
    
    def assess_data_source_reliability(self) -> List[DataSourceInfo]:
        """
        Assess reliability of data sources
        """
        print("\n" + "="*70)
        print("  DATA SOURCE RELIABILITY ASSESSMENT")
        print("="*70)
        
        sources = []
        
        # Calculate source metrics
        completeness = 1 - (self.df.isnull().sum().sum() / (len(self.df) * len(self.df.columns)))
        
        # Check for data freshness (using timestamp columns if available)
        timestamp_cols = [c for c in self.df.columns if 'date' in c.lower() or 'time' in c.lower()]
        last_updated = "Unknown"
        if timestamp_cols and self.validation_depth != 'quick':
            latest = self.df[timestamp_cols[0]].max() if pd.api.types.is_datetime64_any_dtype(self.df[timestamp_cols[0]]) else "Unknown"
            last_updated = str(latest)[:10] if latest != "Unknown" else "Unknown"
        
        # Calculate consistency score
        consistency = self._calculate_consistency_score()
        
        # Calculate reliability score
        reliability_score = (completeness * 0.4 + consistency * 0.6) * 100
        
        issues = []
        if completeness < 0.95:
            issues.append(f"Low completeness: {completeness*100:.1f}%")
        if consistency < 0.9:
            issues.append(f"Data inconsistencies detected")
        
        source_info = DataSourceInfo(
            name="Primary Dataset",
            reliability_score=reliability_score,
            last_updated=last_updated,
            data_volume=len(self.df),
            completeness=completeness,
            issues=issues
        )
        sources.append(source_info)
        
        print(f"\n[SOURCE ASSESSMENT RESULTS]")
        print(f"   Reliability Score: {reliability_score:.1f}/100")
        print(f"   Data Volume: {len(self.df):,} records")
        print(f"   Completeness: {completeness*100:.1f}%")
        print(f"   Consistency: {consistency*100:.1f}%")
        
        if issues:
            print(f"   Issues: {', '.join(issues)}")
        
        reliability_level = "EXCELLENT" if reliability_score >= 90 else "GOOD" if reliability_score >= 70 else "FAIR" if reliability_score >= 50 else "POOR"
        print(f"   Reliability Level: {reliability_level}")
        
        if reliability_score < 70:
            self.anomalies.append({
                'type': 'Data Source',
                'severity': 'HIGH' if reliability_score < 50 else 'MEDIUM',
                'message': f"Low data source reliability ({reliability_score:.1f}%)",
                'recommendation': "Review data collection and preprocessing pipeline"
            })
        
        self.data_sources = sources
        return sources
    
    def _calculate_consistency_score(self) -> float:
        """Calculate data consistency score"""
        try:
            # Check for duplicate rows
            duplicate_ratio = self.df.duplicated().sum() / len(self.df)
            
            # Check for constant columns
            constant_cols = sum(1 for col in self.df.columns if self.df[col].nunique() == 1)
            constant_ratio = constant_cols / len(self.df.columns) if len(self.df.columns) > 0 else 0
            
            # Check for logical consistency in numeric columns
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns
            logical_issues = 0
            for col in numeric_cols:
                if self.df[col].min() < 0 and col not in ['profit', 'change', 'difference']:
                    logical_issues += 1
            
            consistency_score = 1 - (duplicate_ratio * 0.5 + constant_ratio * 0.3 + (logical_issues / len(numeric_cols)) * 0.2 if numeric_cols.any() else 0)
            return max(0, min(1, consistency_score))
            
        except Exception as e:
            print(f"[WARNING] Consistency calculation failed: {e}")
            return 0.8
    
    # ========================================================================
    # DATA COMPLETENESS ASSESSMENT
    # ========================================================================
    
    def assess_data_completeness(self) -> Dict[str, Any]:
        """
        Assess data completeness including missing values and duplicates
        """
        print("\n" + "="*70)
        print("  DATA COMPLETENESS ASSESSMENT")
        print("="*70)
        
        # Missing values analysis
        missing_counts = self.df.isnull().sum()
        missing_percent = (missing_counts / len(self.df)) * 100
        
        # Columns with missing data
        cols_with_missing = missing_percent[missing_percent > 0].to_dict()
        
        # Duplicate analysis
        duplicate_count = self.df.duplicated().sum()
        duplicate_percent = (duplicate_count / len(self.df)) * 100
        
        # Overall completeness score
        completeness_score = 100 - (missing_percent.mean() + duplicate_percent)
        completeness_score = max(0, min(100, completeness_score))
        
        # Determine completeness level
        if completeness_score >= 95:
            level = DataQualityLevel.EXCELLENT
        elif completeness_score >= 85:
            level = DataQualityLevel.GOOD
        elif completeness_score >= 70:
            level = DataQualityLevel.FAIR
        else:
            level = DataQualityLevel.POOR
        
        print(f"\n[COMPLETENESS RESULTS]")
        print(f"   Overall Completeness: {completeness_score:.1f}/100 ({level.value})")
        print(f"   Missing Values: {missing_counts.sum()} ({missing_percent.mean():.1f}% avg per column)")
        print(f"   Duplicate Rows: {duplicate_count} ({duplicate_percent:.2f}%)")
        
        if cols_with_missing:
            print(f"\n   Columns with Missing Data:")
            for col, pct in list(cols_with_missing.items())[:10]:
                print(f"      {col}: {pct:.1f}% missing")
        
        if missing_percent.mean() > 10:
            self.anomalies.append({
                'type': 'Data Completeness',
                'severity': 'HIGH' if missing_percent.mean() > 20 else 'MEDIUM',
                'message': f"High rate of missing data ({missing_percent.mean():.1f}% average)",
                'recommendation': "Investigate data collection issues and implement imputation"
            })
        
        if duplicate_percent > 5:
            self.anomalies.append({
                'type': 'Data Completeness',
                'severity': 'MEDIUM',
                'message': f"Duplicate rows detected ({duplicate_percent:.1f}%)",
                'recommendation': "Remove duplicates or investigate duplication source"
            })
        
        return {
            'completeness_score': completeness_score,
            'level': level.value,
            'missing_percentage': missing_percent.mean(),
            'duplicate_percentage': duplicate_percent,
            'columns_with_missing': cols_with_missing
        }
    
    # ========================================================================
    # DATA QUALITY VALIDATION
    # ========================================================================
    
    def validate_data_quality(self) -> List[QualityMetric]:
        """
        Validate data quality across multiple dimensions
        """
        print("\n" + "="*70)
        print("  DATA QUALITY VALIDATION")
        print("="*70)
        
        metrics = []
        
        # 1. Data Type Consistency
        expected_types = self._infer_expected_types()
        type_mismatches = 0
        for col, expected in expected_types.items():
            actual = str(self.df[col].dtype)
            if expected not in actual and expected != 'any':
                type_mismatches += 1
        
        type_consistency = (1 - type_mismatches / len(self.df.columns)) * 100 if len(self.df.columns) > 0 else 100
        metrics.append(QualityMetric(
            name="Data Type Consistency",
            value=type_consistency,
            threshold=90,
            status="PASS" if type_consistency >= 90 else "FAIL",
            recommendation="Review column data types and ensure consistency" if type_consistency < 90 else "OK"
        ))
        
        # 2. Value Range Validation
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        out_of_range_count = 0
        for col in numeric_cols:
            if self.df[col].min() < 0 and col not in ['profit', 'change']:
                out_of_range_count += 1
            if self.df[col].max() > 1e10:
                out_of_range_count += 1
        
        range_validity = (1 - out_of_range_count / max(1, len(numeric_cols))) * 100
        metrics.append(QualityMetric(
            name="Value Range Validity",
            value=range_validity,
            threshold=95,
            status="PASS" if range_validity >= 95 else "FAIL",
            recommendation="Check for out-of-range or invalid values" if range_validity < 95 else "OK"
        ))
        
        # 3. Uniqueness of Identifiers
        id_like_cols = [c for c in self.df.columns if 'id' in c.lower() or 'key' in c.lower()]
        uniqueness_scores = []
        for col in id_like_cols:
            uniqueness = self.df[col].nunique() / len(self.df) * 100
            uniqueness_scores.append(uniqueness)
        
        avg_uniqueness = np.mean(uniqueness_scores) if uniqueness_scores else 100
        metrics.append(QualityMetric(
            name="Identifier Uniqueness",
            value=avg_uniqueness,
            threshold=95,
            status="PASS" if avg_uniqueness >= 95 else "WARN",
            recommendation="Check for duplicate identifiers" if avg_uniqueness < 95 else "OK"
        ))
        
        # 4. Outlier Detection
        outlier_ratio = self._detect_outliers()
        outlier_score = max(0, 100 - outlier_ratio * 100)
        metrics.append(QualityMetric(
            name="Outlier Ratio",
            value=outlier_score,
            threshold=80,
            status="PASS" if outlier_score >= 80 else "WARN",
            recommendation="Investigate outliers and consider robust statistical methods" if outlier_score < 80 else "OK"
        ))
        
        # 5. Data Freshness (if date columns exist)
        date_cols = [c for c in self.df.columns if 'date' in c.lower() or 'timestamp' in c.lower()]
        if date_cols and self.validation_depth != 'quick':
            try:
                latest_date = pd.to_datetime(self.df[date_cols[0]]).max()
                days_old = (datetime.now() - latest_date).days if not pd.isna(latest_date) else 365
                freshness = max(0, 100 - (days_old / 365 * 100))
                metrics.append(QualityMetric(
                    name="Data Freshness",
                    value=freshness,
                    threshold=70,
                    status="PASS" if freshness >= 70 else "WARN",
                    recommendation="Update data source" if freshness < 70 else "OK"
                ))
            except:
                pass
        
        print(f"\n[QUALITY METRICS SUMMARY]")
        for metric in metrics:
            status_icon = "✅" if metric.status == "PASS" else "⚠️" if metric.status == "WARN" else "❌"
            print(f"   {status_icon} {metric.name}: {metric.value:.1f}% ({metric.status})")
        
        self.quality_metrics = metrics
        return metrics
    
    def _infer_expected_types(self) -> Dict[str, str]:
        """Infer expected data types based on column names"""
        expected = {}
        for col in self.df.columns:
            col_lower = col.lower()
            if any(x in col_lower for x in ['id', 'key', 'code']):
                expected[col] = 'object'
            elif any(x in col_lower for x in ['date', 'time', 'timestamp']):
                expected[col] = 'datetime'
            elif any(x in col_lower for x in ['age', 'count', 'number', 'amount', 'value', 'price', 'cost']):
                expected[col] = 'int64|float64'
            else:
                expected[col] = 'any'
        return expected
    
    def _detect_outliers(self) -> float:
        """Detect outlier ratio in numeric columns"""
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return 0
        
        outlier_counts = 0
        total_values = 0
        
        for col in numeric_cols:
            data = self.df[col].dropna()
            if len(data) > 0:
                Q1 = data.quantile(0.25)
                Q3 = data.quantile(0.75)
                IQR = Q3 - Q1
                outliers = ((data < (Q1 - 1.5 * IQR)) | (data > (Q3 + 1.5 * IQR))).sum()
                outlier_counts += outliers
                total_values += len(data)
        
        return outlier_counts / total_values if total_values > 0 else 0
    
    # ========================================================================
    # LABELING QUALITY ASSESSMENT
    # ========================================================================
    
    def assess_labeling_quality(self) -> Dict[str, Any]:
        """
        Assess quality of data labels (if target column exists)
        """
        print("\n" + "="*70)
        print("  LABELING QUALITY ASSESSMENT")
        print("="*70)
        
        if self.target_column is None or self.target_column not in self.df.columns:
            print("   No target column specified - skipping labeling assessment")
            return {'status': 'SKIPPED', 'message': 'No target column provided'}
        
        target = self.df[self.target_column]
        
        # Label distribution
        label_counts = target.value_counts()
        label_proportions = target.value_counts(normalize=True)
        
        # Check for label imbalance
        min_class_ratio = label_proportions.min() if len(label_proportions) > 0 else 1
        is_imbalanced = min_class_ratio < 0.1
        
        # Check for missing labels
        missing_labels = target.isnull().sum()
        
        # Check for label consistency (if numeric labels)
        label_consistency = 100
        if pd.api.types.is_numeric_dtype(target):
            unique_labels = target.nunique()
            if unique_labels > 20:
                label_consistency = 50  # Too many unique values for classification
            elif unique_labels == 1:
                label_consistency = 0  # Only one class
        
        # Overall labeling quality score
        quality_score = 100
        quality_score -= missing_labels / len(target) * 100
        if is_imbalanced:
            quality_score -= 20
        if label_consistency < 100:
            quality_score = min(quality_score, label_consistency)
        
        quality_score = max(0, quality_score)
        
        print(f"\n[LABELING RESULTS]")
        print(f"   Labeling Quality Score: {quality_score:.1f}/100")
        print(f"   Unique Classes: {len(label_counts)}")
        print(f"   Class Distribution: {dict(label_proportions)}")
        print(f"   Missing Labels: {missing_labels}")
        print(f"   Imbalanced: {'Yes' if is_imbalanced else 'No'} (Min ratio: {min_class_ratio:.3f})")
        
        if is_imbalanced:
            self.anomalies.append({
                'type': 'Labeling Quality',
                'severity': 'HIGH' if min_class_ratio < 0.05 else 'MEDIUM',
                'message': f"Severe class imbalance (minority class ratio: {min_class_ratio:.3f})",
                'recommendation': "Use class weights, oversampling, or collect more data for minority classes"
            })
        
        if missing_labels > 0:
            self.anomalies.append({
                'type': 'Labeling Quality',
                'severity': 'MEDIUM',
                'message': f"Missing labels detected ({missing_labels} samples)",
                'recommendation': "Review labeling process and fill missing labels"
            })
        
        return {
            'quality_score': quality_score,
            'num_classes': len(label_counts),
            'class_distribution': label_proportions.to_dict(),
            'is_imbalanced': is_imbalanced,
            'min_class_ratio': min_class_ratio,
            'missing_labels': missing_labels
        }
    
    # ========================================================================
    # BIAS DETECTION
    # ========================================================================
    
    def detect_data_bias(self) -> List[BiasAssessment]:
        """
        Detect various types of bias in the data
        """
        print("\n" + "="*70)
        print("  BIAS DETECTION")
        print("="*70)
        
        bias_assessments = []
        
        # 1. Representation Bias (demographic imbalance)
        for col in self.sensitive_columns + ['gender', 'race', 'ethnicity', 'region']:
            if col in self.df.columns:
                distribution = self.df[col].value_counts(normalize=True)
                max_prop = distribution.max()
                
                if max_prop > 0.8:
                    bias_assessments.append(BiasAssessment(
                        bias_type=BiasType.REPRESENTATION_BIAS,
                        severity="HIGH" if max_prop > 0.9 else "MEDIUM",
                        affected_groups=[f"{col}: {group}" for group in distribution[distribution > 0.5].index[:3]],
                        disparity_score=max_prop,
                        recommendation=f"Collect more data for underrepresented groups in '{col}'"
                    ))
        
        # 2. Sampling Bias (compare with expected distribution)
        # Check if target distribution matches expected
        if self.target_column and self.target_column in self.df.columns:
            target_dist = self.df[self.target_column].value_counts(normalize=True)
            uniform_dist = np.ones(len(target_dist)) / len(target_dist)
            js_divergence = jensenshannon(list(target_dist.values), uniform_dist)
            
            if js_divergence > 0.3:
                bias_assessments.append(BiasAssessment(
                    bias_type=BiasType.SAMPLING_BIAS,
                    severity="MEDIUM",
                    affected_groups=["Target variable distribution"],
                    disparity_score=js_divergence,
                    recommendation="Target distribution differs significantly from expected"
                ))
        
        # 3. Temporal Bias (if date columns exist)
        date_cols = [c for c in self.df.columns if 'date' in c.lower() or 'year' in c.lower()]
        if date_cols and self.validation_depth != 'quick':
            try:
                years = pd.to_datetime(self.df[date_cols[0]]).dt.year.dropna()
                if len(years.unique()) > 1:
                    year_dist = years.value_counts(normalize=True)
                    if year_dist.iloc[0] > 0.7:
                        bias_assessments.append(BiasAssessment(
                            bias_type=BiasType.TEMPORAL_BIAS,
                            severity="MEDIUM",
                            affected_groups=[f"Year: {year_dist.index[0]}"],
                            disparity_score=year_dist.iloc[0],
                            recommendation="Data is heavily biased toward recent time periods"
                        ))
            except:
                pass
        
        print(f"\n[BIAS ASSESSMENT RESULTS]")
        if bias_assessments:
            for bias in bias_assessments:
                severity_icon = "🔴" if bias.severity == "HIGH" else "🟠" if bias.severity == "MEDIUM" else "🟡"
                print(f"\n   {severity_icon} {bias.bias_type.value} ({bias.severity})")
                print(f"      Affected: {', '.join(bias.affected_groups[:3])}")
                print(f"      Disparity: {bias.disparity_score:.2f}")
                print(f"      Fix: {bias.recommendation}")
                
                self.anomalies.append({
                    'type': 'Data Bias',
                    'severity': bias.severity,
                    'message': f"{bias.bias_type.value} detected",
                    'recommendation': bias.recommendation
                })
        else:
            print("   No significant biases detected")
        
        self.bias_assessments = bias_assessments
        return bias_assessments
    
    # ========================================================================
    # DATA PREPROCESSING VALIDATION
    # ========================================================================
    
    def validate_preprocessing(self) -> Dict[str, Any]:
        """
        Validate data preprocessing steps
        """
        print("\n" + "="*70)
        print("  PREPROCESSING VALIDATION")
        print("="*70)
        
        preprocessing_checks = {
            'scaling_normalization': False,
            'encoding_categorical': False,
            'feature_engineering': False,
            'outlier_treatment': False
        }
        
        # Check if scaling might be needed
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            ranges = self.df[numeric_cols].max() - self.df[numeric_cols].min()
            if (ranges > 100).any():
                preprocessing_checks['scaling_normalization'] = True
                print("   ⚠️ Scaling/Normalization recommended: Large value ranges detected")
        
        # Check categorical encoding needs
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            preprocessing_checks['encoding_categorical'] = True
            print(f"   ℹ️ Categorical encoding needed: {len(categorical_cols)} categorical columns")
        
        # Check for feature engineering opportunities
        date_cols = [c for c in self.df.columns if 'date' in c.lower()]
        if date_cols:
            preprocessing_checks['feature_engineering'] = True
            print("   ℹ️ Feature engineering opportunities: Date columns detected")
        
        # Outlier detection
        outlier_ratio = self._detect_outliers()
        if outlier_ratio > 0.05:
            preprocessing_checks['outlier_treatment'] = True
            print(f"   ⚠️ Outlier treatment recommended: {outlier_ratio*100:.1f}% outliers detected")
        
        return preprocessing_checks
    
    # ========================================================================
    # COMPREHENSIVE REPORTING
    # ========================================================================
    
    def generate_data_quality_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive data quality report
        """
        print("\n" + "="*70)
        print("  DATA QUALITY REPORT")
        print("="*70)
        
        # Calculate overall quality score
        completeness_data = self.assess_data_completeness()
        quality_metrics = self.validate_data_quality()
        labeling_data = self.assess_labeling_quality() if self.target_column else {'quality_score': 100}
        
        overall_quality = (completeness_data.get('completeness_score', 0) * 0.3 +
                          np.mean([m.value for m in quality_metrics]) * 0.4 +
                          labeling_data.get('quality_score', 100) * 0.3)
        
        # Determine quality level
        if overall_quality >= 90:
            quality_level = "EXCELLENT"
            recommendation = "Data quality is excellent. Ready for modeling."
        elif overall_quality >= 75:
            quality_level = "GOOD"
            recommendation = "Data quality is good. Minor improvements recommended."
        elif overall_quality >= 60:
            quality_level = "FAIR"
            recommendation = "Data quality needs improvement before modeling."
        else:
            quality_level = "POOR"
            recommendation = "Data quality is poor. Major cleaning required."
        
        print(f"\n[OVERALL DATA QUALITY]")
        print(f"   Score: {overall_quality:.1f}/100")
        print(f"   Level: {quality_level}")
        print(f"   Recommendation: {recommendation}")
        
        print(f"\n[DIMENSION SCORES]")
        print(f"   Completeness: {completeness_data.get('completeness_score', 0):.1f}/100")
        print(f"   Quality Metrics: {np.mean([m.value for m in quality_metrics]):.1f}/100")
        if self.target_column:
            print(f"   Labeling Quality: {labeling_data.get('quality_score', 0):.1f}/100")
        
        if self.anomalies:
            print(f"\n[ANOMALIES DETECTED]")
            for anomaly in self.anomalies[:5]:
                print(f"   [{anomaly['severity']}] {anomaly['message'][:80]}")
        
        # Save report
        self._save_report(overall_quality, quality_level, recommendation)
        
        # Create visualizations
        self._create_visualizations()
        
        return {
            'overall_quality': overall_quality,
            'quality_level': quality_level,
            'recommendation': recommendation,
            'completeness': completeness_data,
            'quality_metrics': [{'name': m.name, 'value': m.value, 'status': m.status} for m in quality_metrics],
            'anomalies': self.anomalies
        }
    
    def _save_report(self, score: float, level: str, recommendation: str):
        """Save data quality report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"data_quality_report_{timestamp}.txt"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("DATA QUALITY VALIDATION REPORT\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*70 + "\n\n")
            
            f.write("EXECUTIVE SUMMARY:\n")
            f.write(f"  Overall Quality Score: {score:.1f}/100\n")
            f.write(f"  Quality Level: {level}\n")
            f.write(f"  Recommendation: {recommendation}\n\n")
            
            f.write("DATA CHARACTERISTICS:\n")
            f.write(f"  Rows: {len(self.df):,}\n")
            f.write(f"  Columns: {len(self.df.columns)}\n")
            f.write(f"  Missing Values: {self.df.isnull().sum().sum():,}\n")
            f.write(f"  Duplicate Rows: {self.df.duplicated().sum():,}\n\n")
            
            if self.anomalies:
                f.write("ANOMALIES DETECTED:\n")
                for anomaly in self.anomalies:
                    f.write(f"  [{anomaly['severity']}] {anomaly['message']}\n")
                    f.write(f"    → {anomaly['recommendation']}\n")
        
        print(f"\n[SAVED] Report: '{filename}'")
    
    def _create_visualizations(self):
        """Create data quality visualizations"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            
            # 1. Missing values heatmap
            ax = axes[0, 0]
            missing_pct = (self.df.isnull().sum() / len(self.df)) * 100
            if missing_pct.sum() > 0:
                missing_data = missing_pct[missing_pct > 0].sort_values(ascending=False)
                if len(missing_data) > 0:
                    ax.barh(range(len(missing_data)), missing_data.values, color='coral')
                    ax.set_yticks(range(len(missing_data)))
                    ax.set_yticklabels(missing_data.index)
                    ax.set_xlabel('Missing Percentage (%)')
                    ax.set_title('Columns with Missing Data')
            else:
                ax.text(0.5, 0.5, 'No Missing Data', ha='center', va='center', transform=ax.transAxes)
                ax.set_title('Missing Data Analysis')
            
            # 2. Class distribution (if target exists)
            ax = axes[0, 1]
            if self.target_column and self.target_column in self.df.columns:
                target_dist = self.df[self.target_column].value_counts()
                ax.pie(target_dist.values, labels=target_dist.index.astype(str), autopct='%1.1f%%')
                ax.set_title(f'Target Distribution: {self.target_column}')
            else:
                # Show numeric column distribution
                numeric_cols = self.df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    sample_col = numeric_cols[0]
                    ax.hist(self.df[sample_col].dropna(), bins=30, color='steelblue', edgecolor='black')
                    ax.set_xlabel(sample_col)
                    ax.set_ylabel('Frequency')
                    ax.set_title(f'Distribution: {sample_col}')
            
            # 3. Correlation heatmap
            ax = axes[1, 0]
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 1:
                corr = self.df[numeric_cols].corr()
                im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
                ax.set_xticks(range(len(numeric_cols)))
                ax.set_yticks(range(len(numeric_cols)))
                ax.set_xticklabels(numeric_cols, rotation=45, ha=right)
                ax.set_yticklabels(numeric_cols)
                ax.set_title('Feature Correlation Matrix')
                plt.colorbar(im, ax=ax)
            
            # 4. Quality metrics gauge
            ax = axes[1, 1]
            quality_scores = {
                'Completeness': self.assess_data_completeness().get('completeness_score', 0),
                'Quality': np.mean([m.value for m in self.quality_metrics]) if self.quality_metrics else 0,
                'Labeling': self.assess_labeling_quality().get('quality_score', 0) if self.target_column else 100
            }
            categories = list(quality_scores.keys())
            scores = list(quality_scores.values())
            colors = ['green' if s >= 80 else 'orange' if s >= 60 else 'red' for s in scores]
            bars = ax.bar(categories, scores, color=colors)
            ax.set_ylabel('Score')
            ax.set_title('Data Quality Dimension Scores')
            ax.set_ylim(0, 100)
            for bar, score in zip(bars, scores):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                       f'{score:.0f}', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig('data_quality_dashboard.png', dpi=150, bbox_inches='tight')
            print("[PLOT] Data quality dashboard saved: 'data_quality_dashboard.png'")
            plt.close()
            
        except Exception as e:
            print(f"[WARNING] Visualization failed: {e}")
    
    def run_validation(self) -> Dict[str, Any]:
        """
        Run complete data validation suite
        """
        print("\n" + "📊"*35)
        print("  STARTING COMPREHENSIVE DATA VALIDATION")
        print("📊"*35)
        
        # Run all assessments
        self.assess_data_source_reliability()
        completeness = self.assess_data_completeness()
        quality_metrics = self.validate_data_quality()
        labeling = self.assess_labeling_quality()
        bias = self.detect_data_bias()
        preprocessing = self.validate_preprocessing()
        
        # Generate final report
        report = self.generate_data_quality_report()
        
        print("\n" + "📊"*35)
        print("  DATA VALIDATION COMPLETE")
        print("📊"*35)
        
        return report


# ============================================================================
# QUICK START EXAMPLES
# ============================================================================

def demo_validation():
    """Demo data validation"""
    print("\n" + "="*70)
    print("  DEMO: DATA VALIDATION")
    print("="*70)
    
    validator = DataValidator(
        application_domain='general',
        validation_depth='comprehensive'
    )
    
    report = validator.run_validation()
    
    return validator


def medical_data_example():
    """Medical data validation example"""
    print("\n" + "="*70)
    print("  MEDICAL DATA EXAMPLE")
    print("="*70)
    
    # Create medical dataset
    np.random.seed(42)
    n = 5000
    
    data = {
        'patient_id': range(n),
        'age': np.random.normal(55, 15, n).clip(0, 120),
        'gender': np.random.choice(['M', 'F'], n, p=[0.48, 0.52]),
        'race': np.random.choice(['White', 'Black', 'Hispanic', 'Asian'], n, p=[0.6, 0.15, 0.15, 0.1]),
        'diagnosis': np.random.choice(['Disease A', 'Disease B', 'Disease C', 'Healthy'], n, p=[0.2, 0.2, 0.1, 0.5]),
        'treatment_outcome': np.random.choice(['Success', 'Failure'], n, p=[0.85, 0.15])
    }
    
    df = pd.DataFrame(data)
    
    # Add some issues
    missing_idx = np.random.choice(n, size=200, replace=False)
    df.loc[missing_idx, 'treatment_outcome'] = np.nan
    
    validator = DataValidator(
        df=df,
        target_column='treatment_outcome',
        sensitive_columns=['race', 'gender'],
        application_domain='medical',
        validation_depth='comprehensive'
    )
    
    report = validator.run_validation()
    
    return validator


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════════════════╗
║                    DATA VALIDATION MODULE                             ║
║                                                                        ║
║  Validates data quality and quantity for AI/ML systems:              ║
║  ✓ Data Source Reliability                                            ║
║  ✓ Data Completeness (missing values, duplicates)                    ║
║  ✓ Data Quality (types, ranges, outliers)                            ║
║  ✓ Labeling Quality & Balance                                        ║
║  ✓ Bias Detection (representation, sampling, temporal)              ║
║  ✓ Preprocessing Recommendations                                     ║
╚═══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Run demos
    demo_validation()
    print("\n" + "-"*70 + "\n")
    medical_data_example()
    
    print("\n" + "="*70)
    print("  PRODUCTION USAGE GUIDE")
    print("="*70)
    print("""
    1. Basic data validation:
       from data_validator import DataValidator
       
       validator = DataValidator(
           data_path='your_dataset.csv',
           target_column='target',
           sensitive_columns=['gender', 'race'],  # for bias detection
           application_domain='medical'
       )
       
       report = validator.run_validation()
    
    2. Check data readiness:
       if report['quality_level'] in ['EXCELLENT', 'GOOD']:
           print("Data quality sufficient for modeling")
       else:
           print(f"Data quality issues: {report['recommendation']}")
    
    3. Review outputs:
       - data_quality_report_*.txt - Detailed report
       - data_quality_dashboard.png - Visual dashboard
    """)
    
    print("\n[SUCCESS] Data Validation Module ready for production use!")
