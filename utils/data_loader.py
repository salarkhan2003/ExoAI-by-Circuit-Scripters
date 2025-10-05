"""
Data loading and validation utilities for exoplanet detection platform.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings
from dataclasses import dataclass
from data_format_detector import DataFormatDetector

@dataclass
class ValidationResult:
    """Results of data validation"""
    is_valid: bool
    errors: List[str]
    warnings: List[str]
    suggestions: List[str]

@dataclass
class DataQuality:
    """Data quality metrics"""
    total_rows: int
    missing_values: int
    duplicate_rows: int
    outlier_count: int
    time_coverage: float
    flux_range: float
    noise_level: float

class DataLoader:
    """Enhanced data loader with comprehensive validation and preprocessing"""
    
    def __init__(self):
        self.required_columns = ['time', 'flux']
        self.optional_columns = ['flux_err']
        self.format_detector = DataFormatDetector()
        
    def load_lightcurve(self, file_path_or_buffer) -> Tuple[pd.DataFrame, ValidationResult]:
        """
        Load light curve data with comprehensive validation and smart column detection
        
        Args:
            file_path_or_buffer: File path or buffer containing CSV data
            
        Returns:
            Tuple of (DataFrame, ValidationResult)
        """
        try:
            # Load data with flexible parsing
            data = pd.read_csv(file_path_or_buffer, low_memory=False)
            
            # Use smart format detection
            standardized_data, column_mapping = self.format_detector.standardize_dataframe(data)
            
            # Validate the standardized data
            validation = self.validate_data(standardized_data)
            
            # Add format suggestions to validation
            format_suggestions = self.format_detector.get_format_suggestions(data)
            validation.suggestions.extend(format_suggestions)
            
            # Add column mapping info to suggestions
            if column_mapping:
                mapping_info = []
                for new_name, old_name in column_mapping.items():
                    mapping_info.append(f"'{old_name}' → '{new_name}'")
                validation.suggestions.append(f"✅ Auto-mapped columns: {', '.join(mapping_info)}")
            
            return standardized_data, validation
            
        except Exception as e:
            validation = ValidationResult(
                is_valid=False,
                errors=[f"Failed to load data: {str(e)}"],
                warnings=[],
                suggestions=["Check file format and ensure it's a valid CSV with proper encoding"]
            )
            return pd.DataFrame(), validation
    
    def validate_data(self, data: pd.DataFrame) -> ValidationResult:
        """
        Comprehensive data validation with flexible column detection
        
        Args:
            data: DataFrame to validate
            
        Returns:
            ValidationResult with detailed feedback
        """
        errors = []
        warnings = []
        suggestions = []
        
        # Check if data is empty
        if data.empty:
            errors.append("Dataset is empty")
            return ValidationResult(False, errors, warnings, suggestions)
        
        # Check for required columns (should be standardized by now)
        columns = list(data.columns)
        time_col = 'time' if 'time' in columns else None
        flux_col = 'flux' if 'flux' in columns else None
        
        if not time_col:
            errors.append("No time column found after format detection")
            suggestions.append("Ensure your data has a time/date column")
        
        if not flux_col:
            errors.append("No flux column found after format detection")
            suggestions.append("Ensure your data has a brightness/flux column")
        
        # Validate the detected columns
        if time_col and time_col in data.columns:
            if not pd.api.types.is_numeric_dtype(data[time_col]):
                try:
                    # Try to convert to numeric
                    pd.to_numeric(data[time_col], errors='raise')
                except:
                    try:
                        # Try to parse as datetime
                        pd.to_datetime(data[time_col])
                        suggestions.append(f"Time column '{time_col}' appears to be datetime format")
                    except:
                        errors.append(f"Time column '{time_col}' cannot be converted to numeric or datetime")
            else:
                # Check for reasonable time values
                time_values = data[time_col].dropna()
                if len(time_values) > 0:
                    if time_values.min() < 0:
                        warnings.append("Negative time values detected")
                    if not time_values.is_monotonic_increasing:
                        warnings.append("Time values are not monotonically increasing")
                        suggestions.append("Consider sorting data by time")
        
        if flux_col and flux_col in data.columns:
            if not pd.api.types.is_numeric_dtype(data[flux_col]):
                try:
                    pd.to_numeric(data[flux_col], errors='raise')
                except:
                    errors.append(f"Flux column '{flux_col}' must be numeric")
            else:
                # Check for reasonable flux values
                flux_values = data[flux_col].dropna()
                if len(flux_values) > 0:
                    flux_range = flux_values.max() - flux_values.min()
                    if flux_range == 0:
                        warnings.append("Flux values are constant (no variation)")
                        suggestions.append("Check if data contains actual stellar variability")
                    
                    # Check for extreme outliers
                    q1, q3 = flux_values.quantile([0.25, 0.75])
                    iqr = q3 - q1
                    if iqr > 0:
                        extreme_outliers = ((flux_values < q1 - 3*iqr) | (flux_values > q3 + 3*iqr)).sum()
                        if extreme_outliers > len(flux_values) * 0.1:
                            warnings.append(f"High number of extreme outliers detected: {extreme_outliers}")
                            suggestions.append("Consider reviewing data quality or preprocessing")
        
        # Check data size
        if len(data) < 100:
            warnings.append("Dataset is very small (< 100 points)")
            suggestions.append("Larger datasets typically provide better detection accuracy")
        elif len(data) > 100000:
            warnings.append("Very large dataset detected")
            suggestions.append("Processing may take longer; consider data sampling if needed")
        
        # Check for missing values
        missing_count = data.isnull().sum().sum()
        if missing_count > 0:
            missing_percent = (missing_count / (len(data) * len(data.columns))) * 100
            if missing_percent > 10:
                warnings.append(f"High percentage of missing values: {missing_percent:.1f}%")
                suggestions.append("Consider data imputation or cleaning")
            else:
                warnings.append(f"Missing values detected: {missing_count}")
        
        # Check for duplicates
        duplicate_count = data.duplicated().sum()
        if duplicate_count > 0:
            warnings.append(f"Duplicate rows detected: {duplicate_count}")
            suggestions.append("Consider removing duplicate entries")
        
        # Success message if columns were auto-detected
        if time_col and flux_col and not errors:
            suggestions.append(f"✅ Auto-detected columns: Time='{time_col}', Flux='{flux_col}'")
        
        is_valid = len(errors) == 0
        
        return ValidationResult(is_valid, errors, warnings, suggestions)
    
    def get_data_quality_metrics(self, data: pd.DataFrame) -> DataQuality:
        """
        Calculate comprehensive data quality metrics
        
        Args:
            data: DataFrame to analyze
            
        Returns:
            DataQuality object with metrics
        """
        if data.empty:
            return DataQuality(0, 0, 0, 0, 0.0, 0.0, 0.0)
        
        # Clean column names
        columns = [col.strip().lower() for col in data.columns]
        
        # Basic metrics
        total_rows = len(data)
        missing_values = data.isnull().sum().sum()
        duplicate_rows = data.duplicated().sum()
        
        # Time coverage
        time_coverage = 0.0
        if 'time' in columns:
            time_col = data.columns[columns.index('time')]
            time_values = data[time_col].dropna()
            if len(time_values) > 1:
                time_coverage = time_values.max() - time_values.min()
        
        # Flux metrics
        flux_range = 0.0
        noise_level = 0.0
        outlier_count = 0
        
        if 'flux' in columns:
            flux_col = data.columns[columns.index('flux')]
            flux_values = data[flux_col].dropna()
            
            if len(flux_values) > 0:
                flux_range = flux_values.max() - flux_values.min()
                noise_level = flux_values.std()
                
                # Count outliers using IQR method
                q1, q3 = flux_values.quantile([0.25, 0.75])
                iqr = q3 - q1
                outlier_mask = (flux_values < q1 - 1.5*iqr) | (flux_values > q3 + 1.5*iqr)
                outlier_count = outlier_mask.sum()
        
        return DataQuality(
            total_rows=total_rows,
            missing_values=missing_values,
            duplicate_rows=duplicate_rows,
            outlier_count=outlier_count,
            time_coverage=time_coverage,
            flux_range=flux_range,
            noise_level=noise_level
        )
    
    def preprocess_data(self, data: pd.DataFrame, 
                       normalize: bool = True,
                       remove_outliers: bool = True,
                       outlier_method: str = 'iqr',
                       outlier_threshold: float = 1.5) -> pd.DataFrame:
        """
        Preprocess light curve data
        
        Args:
            data: Input DataFrame
            normalize: Whether to normalize flux values
            remove_outliers: Whether to remove outliers
            outlier_method: Method for outlier detection ('iqr' or 'zscore')
            outlier_threshold: Threshold for outlier detection
            
        Returns:
            Preprocessed DataFrame
        """
        processed = data.copy()
        
        # Clean column names
        processed.columns = processed.columns.str.strip().str.lower()
        
        if 'flux' not in processed.columns:
            return processed
        
        # Remove missing values
        processed = processed.dropna(subset=['flux']).reset_index(drop=True)
        
        # Normalize flux
        if normalize:
            flux_median = processed['flux'].median()
            if flux_median != 0:
                processed['flux'] = processed['flux'] / flux_median
        
        # Remove outliers
        if remove_outliers:
            if outlier_method == 'iqr':
                q1 = processed['flux'].quantile(0.25)
                q3 = processed['flux'].quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - outlier_threshold * iqr
                upper_bound = q3 + outlier_threshold * iqr
                
                outlier_mask = (processed['flux'] >= lower_bound) & (processed['flux'] <= upper_bound)
                processed = processed[outlier_mask].reset_index(drop=True)
                
            elif outlier_method == 'zscore':
                z_scores = np.abs((processed['flux'] - processed['flux'].mean()) / processed['flux'].std())
                processed = processed[z_scores <= outlier_threshold].reset_index(drop=True)
        
        return processed
    
    def detect_transits(self, data: pd.DataFrame, 
                       depth_threshold: float = 0.001,
                       duration_min: int = 3) -> List[Dict]:
        """
        Simple transit detection algorithm
        
        Args:
            data: Preprocessed light curve data
            depth_threshold: Minimum depth for transit detection
            duration_min: Minimum duration in data points
            
        Returns:
            List of detected transit events
        """
        if 'flux' not in data.columns or len(data) < duration_min:
            return []
        
        transits = []
        flux = data['flux'].values
        time = data['time'].values if 'time' in data.columns else np.arange(len(flux))
        
        # Simple moving average for baseline
        window_size = max(50, len(flux) // 20)
        baseline = pd.Series(flux).rolling(window=window_size, center=True).median().fillna(method='bfill').fillna(method='ffill')
        
        # Find dips below threshold
        dips = flux < (baseline - depth_threshold)
        
        # Group consecutive dips
        dip_groups = []
        current_group = []
        
        for i, is_dip in enumerate(dips):
            if is_dip:
                current_group.append(i)
            else:
                if len(current_group) >= duration_min:
                    dip_groups.append(current_group)
                current_group = []
        
        # Add final group if it exists
        if len(current_group) >= duration_min:
            dip_groups.append(current_group)
        
        # Convert to transit events
        for group in dip_groups:
            start_idx, end_idx = group[0], group[-1]
            depth = baseline[start_idx:end_idx+1].mean() - flux[start_idx:end_idx+1].min()
            
            transit = {
                'start_time': time[start_idx],
                'end_time': time[end_idx],
                'start_idx': start_idx,
                'end_idx': end_idx,
                'depth': depth,
                'duration': time[end_idx] - time[start_idx] if 'time' in data.columns else end_idx - start_idx
            }
            transits.append(transit)
        
        return transits