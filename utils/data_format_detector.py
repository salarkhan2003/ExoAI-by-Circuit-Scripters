"""
Smart data format detection and column mapping for various astronomical data formats
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import re

class DataFormatDetector:
    """Detect and standardize various astronomical data formats"""
    
    def __init__(self):
        # Common column name patterns
        self.time_patterns = [
            r'time', r'date', r'timestamp', r'bjd', r'hjd', r'mjd', r'jd',
            r't', r'day', r'epoch', r'phase', r'period'
        ]
        
        self.flux_patterns = [
            r'flux', r'brightness', r'magnitude', r'mag', r'intensity',
            r'counts', r'signal', r'photometry', r'phot', r'lc', r'lightcurve'
        ]
        
        self.error_patterns = [
            r'error', r'err', r'uncertainty', r'sigma', r'std', r'noise'
        ]
    
    def detect_columns(self, data: pd.DataFrame) -> Dict[str, Optional[str]]:
        """
        Detect time, flux, and error columns in the dataframe
        
        Args:
            data: Input dataframe
            
        Returns:
            Dictionary with detected column names
        """
        columns = list(data.columns)
        detected = {'time': None, 'flux': None, 'error': None}
        
        # Score each column for each type
        time_scores = self._score_columns(columns, self.time_patterns, data, 'time')
        flux_scores = self._score_columns(columns, self.flux_patterns, data, 'flux')
        error_scores = self._score_columns(columns, self.error_patterns, data, 'error')
        
        # Select best matches
        if time_scores:
            detected['time'] = max(time_scores, key=time_scores.get)
        
        if flux_scores:
            detected['flux'] = max(flux_scores, key=flux_scores.get)
        
        if error_scores:
            detected['error'] = max(error_scores, key=error_scores.get)
        
        # Fallback: use first two numeric columns if no clear matches
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        
        if not detected['time'] and len(numeric_cols) >= 1:
            # Look for monotonic increasing column (likely time)
            for col in numeric_cols:
                if self._is_likely_time_column(data[col]):
                    detected['time'] = col
                    break
            
            # If still no time column, use first numeric
            if not detected['time']:
                detected['time'] = numeric_cols[0]
        
        if not detected['flux'] and len(numeric_cols) >= 2:
            # Use second numeric column, or first if it's not the time column
            remaining_cols = [col for col in numeric_cols if col != detected['time']]
            if remaining_cols:
                detected['flux'] = remaining_cols[0]
        
        return detected
    
    def _score_columns(self, columns: List[str], patterns: List[str], 
                      data: pd.DataFrame, col_type: str) -> Dict[str, float]:
        """Score columns based on name patterns and data characteristics"""
        scores = {}
        
        for col in columns:
            score = 0.0
            col_lower = col.lower().strip()
            
            # Name-based scoring
            for pattern in patterns:
                if re.search(pattern, col_lower):
                    score += 10.0
                    if col_lower == pattern:  # Exact match bonus
                        score += 5.0
            
            # Data-based scoring
            if pd.api.types.is_numeric_dtype(data[col]):
                score += 5.0
                
                if col_type == 'time':
                    if self._is_likely_time_column(data[col]):
                        score += 10.0
                elif col_type == 'flux':
                    if self._is_likely_flux_column(data[col]):
                        score += 10.0
                elif col_type == 'error':
                    if self._is_likely_error_column(data[col]):
                        score += 10.0
            
            if score > 0:
                scores[col] = score
        
        return scores
    
    def _is_likely_time_column(self, series: pd.Series) -> bool:
        """Check if a series looks like time data"""
        try:
            values = series.dropna()
            if len(values) < 2:
                return False
            
            # Check if monotonic increasing
            if values.is_monotonic_increasing:
                return True
            
            # Check if values are in reasonable time ranges
            min_val, max_val = values.min(), values.max()
            
            # Common astronomical time formats
            if 2400000 < min_val < 2500000:  # Julian Date range
                return True
            if 50000 < min_val < 70000:  # Modified Julian Date
                return True
            if 0 < max_val - min_val < 10000:  # Days from some epoch
                return True
                
        except:
            pass
        
        return False
    
    def _is_likely_flux_column(self, series: pd.Series) -> bool:
        """Check if a series looks like flux/brightness data"""
        try:
            values = series.dropna()
            if len(values) < 10:
                return False
            
            # Check coefficient of variation (should have some variability)
            mean_val = values.mean()
            std_val = values.std()
            
            if mean_val != 0:
                cv = std_val / abs(mean_val)
                # Typical stellar variability: 0.0001 to 0.1
                if 0.00001 < cv < 1.0:
                    return True
            
            # Check if values are positive (typical for flux)
            if (values > 0).all():
                return True
                
        except:
            pass
        
        return False
    
    def _is_likely_error_column(self, series: pd.Series) -> bool:
        """Check if a series looks like error/uncertainty data"""
        try:
            values = series.dropna()
            if len(values) < 10:
                return False
            
            # Error columns are typically:
            # - All positive
            # - Smaller than the main signal
            # - Relatively constant
            
            if (values > 0).all():
                cv = values.std() / values.mean() if values.mean() != 0 else 0
                if cv < 0.5:  # Errors shouldn't vary too much
                    return True
                    
        except:
            pass
        
        return False
    
    def standardize_dataframe(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
        """
        Standardize dataframe with detected columns
        
        Args:
            data: Input dataframe
            
        Returns:
            Tuple of (standardized_dataframe, column_mapping)
        """
        detected = self.detect_columns(data)
        standardized = data.copy()
        mapping = {}
        
        # Rename detected columns to standard names
        if detected['time']:
            if detected['time'] != 'time':
                standardized = standardized.rename(columns={detected['time']: 'time'})
                mapping['time'] = detected['time']
        
        if detected['flux']:
            if detected['flux'] != 'flux':
                standardized = standardized.rename(columns={detected['flux']: 'flux'})
                mapping['flux'] = detected['flux']
        
        if detected['error']:
            if detected['error'] != 'flux_err':
                standardized = standardized.rename(columns={detected['error']: 'flux_err'})
                mapping['flux_err'] = detected['error']
        
        return standardized, mapping
    
    def get_format_suggestions(self, data: pd.DataFrame) -> List[str]:
        """Get suggestions for improving data format"""
        suggestions = []
        detected = self.detect_columns(data)
        
        if not detected['time']:
            suggestions.append("No clear time column detected. Consider renaming your time column to 'time'")
        
        if not detected['flux']:
            suggestions.append("No clear flux column detected. Consider renaming your brightness column to 'flux'")
        
        # Check data quality
        if detected['time'] and detected['time'] in data.columns:
            time_col = data[detected['time']]
            if not time_col.is_monotonic_increasing:
                suggestions.append("Time values are not in ascending order. Consider sorting your data by time")
        
        if detected['flux'] and detected['flux'] in data.columns:
            flux_col = data[detected['flux']]
            if flux_col.std() == 0:
                suggestions.append("Flux values are constant. Check if your data contains actual brightness variations")
        
        # Check for missing values
        missing_count = data.isnull().sum().sum()
        if missing_count > 0:
            suggestions.append(f"Dataset contains {missing_count} missing values. Consider data cleaning")
        
        return suggestions