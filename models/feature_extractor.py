"""
Feature extraction utilities for exoplanet detection.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy import stats
from scipy.signal import find_peaks, periodogram
from sklearn.preprocessing import StandardScaler
import warnings

class FeatureExtractor:
    """Extract features from light curve data for machine learning"""
    
    def __init__(self):
        self.feature_names = []
        self.scaler = StandardScaler()
        
    def extract_features(self, data: pd.DataFrame, 
                        include_transit_features: bool = True,
                        include_periodicity_features: bool = True,
                        include_statistical_features: bool = True) -> np.ndarray:
        """
        Extract comprehensive features from light curve data
        
        Args:
            data: DataFrame with time and flux columns
            include_transit_features: Whether to include transit-specific features
            include_periodicity_features: Whether to include periodicity features
            include_statistical_features: Whether to include statistical features
            
        Returns:
            Feature array
        """
        # Clean column names
        columns = {col.strip().lower(): col for col in data.columns}
        
        if 'flux' not in columns:
            raise ValueError("Flux column not found in data")
        
        flux_col = columns['flux']
        time_col = columns.get('time', None)
        
        flux = data[flux_col].values
        time = data[time_col].values if time_col else np.arange(len(flux))
        
        features = []
        feature_names = []
        
        # Statistical features
        if include_statistical_features:
            stat_features, stat_names = self._extract_statistical_features(flux)
            features.extend(stat_features)
            feature_names.extend(stat_names)
        
        # Transit-specific features
        if include_transit_features:
            transit_features, transit_names = self._extract_transit_features(flux, time)
            features.extend(transit_features)
            feature_names.extend(transit_names)
        
        # Periodicity features
        if include_periodicity_features:
            period_features, period_names = self._extract_periodicity_features(flux, time)
            features.extend(period_features)
            feature_names.extend(period_names)
        
        self.feature_names = feature_names
        return np.array(features).reshape(1, -1)
    
    def _extract_statistical_features(self, flux: np.ndarray) -> Tuple[List[float], List[str]]:
        """Extract basic statistical features"""
        features = []
        names = []
        
        # Basic statistics
        features.extend([
            np.mean(flux),
            np.median(flux),
            np.std(flux),
            np.var(flux),
            np.min(flux),
            np.max(flux),
            np.max(flux) - np.min(flux),  # Range
            np.percentile(flux, 25),
            np.percentile(flux, 75),
            np.percentile(flux, 75) - np.percentile(flux, 25),  # IQR
        ])
        
        names.extend([
            'flux_mean', 'flux_median', 'flux_std', 'flux_var',
            'flux_min', 'flux_max', 'flux_range',
            'flux_q25', 'flux_q75', 'flux_iqr'
        ])
        
        # Higher order moments
        try:
            skewness = stats.skew(flux)
            kurtosis = stats.kurtosis(flux)
        except:
            skewness = 0.0
            kurtosis = 0.0
        
        features.extend([skewness, kurtosis])
        names.extend(['flux_skewness', 'flux_kurtosis'])
        
        # Robust statistics
        mad = np.median(np.abs(flux - np.median(flux)))  # Median Absolute Deviation
        features.append(mad)
        names.append('flux_mad')
        
        return features, names
    
    def _extract_transit_features(self, flux: np.ndarray, time: np.ndarray) -> Tuple[List[float], List[str]]:
        """Extract transit-specific features"""
        features = []
        names = []
        
        # Detrend flux for transit detection
        detrended_flux = self._detrend_flux(flux)
        
        # Find dips (potential transits)
        median_flux = np.median(detrended_flux)
        threshold = median_flux - 2 * np.std(detrended_flux)
        
        # Count points below threshold
        dip_points = np.sum(detrended_flux < threshold)
        dip_fraction = dip_points / len(flux)
        
        features.extend([dip_points, dip_fraction])
        names.extend(['dip_points', 'dip_fraction'])
        
        # Find peaks (inverted for dips)
        try:
            peaks, properties = find_peaks(-detrended_flux, 
                                         height=-threshold,
                                         distance=max(1, len(flux) // 50))
            
            num_peaks = len(peaks)
            if num_peaks > 0:
                peak_depths = -detrended_flux[peaks]
                avg_peak_depth = np.mean(peak_depths)
                max_peak_depth = np.max(peak_depths)
                peak_width_avg = np.mean(properties.get('widths', [0]))
            else:
                avg_peak_depth = 0.0
                max_peak_depth = 0.0
                peak_width_avg = 0.0
                
        except:
            num_peaks = 0
            avg_peak_depth = 0.0
            max_peak_depth = 0.0
            peak_width_avg = 0.0
        
        features.extend([num_peaks, avg_peak_depth, max_peak_depth, peak_width_avg])
        names.extend(['num_transit_peaks', 'avg_transit_depth', 'max_transit_depth', 'avg_transit_width'])
        
        # Transit periodicity check
        if num_peaks > 1:
            peak_intervals = np.diff(time[peaks]) if len(time) == len(flux) else np.diff(peaks)
            if len(peak_intervals) > 0:
                period_consistency = 1.0 / (1.0 + np.std(peak_intervals))
                avg_period = np.mean(peak_intervals)
            else:
                period_consistency = 0.0
                avg_period = 0.0
        else:
            period_consistency = 0.0
            avg_period = 0.0
        
        features.extend([period_consistency, avg_period])
        names.extend(['transit_period_consistency', 'avg_transit_period'])
        
        return features, names
    
    def _extract_periodicity_features(self, flux: np.ndarray, time: np.ndarray) -> Tuple[List[float], List[str]]:
        """Extract periodicity and frequency domain features"""
        features = []
        names = []
        
        # Power spectrum analysis
        try:
            if len(time) == len(flux) and len(flux) > 10:
                # Use actual time sampling
                dt = np.median(np.diff(time))
                freqs, power = periodogram(flux - np.mean(flux), fs=1/dt)
            else:
                # Use index-based sampling
                freqs, power = periodogram(flux - np.mean(flux))
            
            # Remove DC component
            freqs = freqs[1:]
            power = power[1:]
            
            if len(power) > 0:
                # Dominant frequency
                dominant_freq_idx = np.argmax(power)
                dominant_freq = freqs[dominant_freq_idx]
                dominant_power = power[dominant_freq_idx]
                
                # Power spectrum statistics
                total_power = np.sum(power)
                power_concentration = dominant_power / total_power if total_power > 0 else 0
                
                # Frequency centroid
                freq_centroid = np.sum(freqs * power) / total_power if total_power > 0 else 0
                
                # High frequency content
                high_freq_threshold = np.percentile(freqs, 75)
                high_freq_power = np.sum(power[freqs > high_freq_threshold])
                high_freq_ratio = high_freq_power / total_power if total_power > 0 else 0
                
            else:
                dominant_freq = 0.0
                dominant_power = 0.0
                power_concentration = 0.0
                freq_centroid = 0.0
                high_freq_ratio = 0.0
                
        except:
            dominant_freq = 0.0
            dominant_power = 0.0
            power_concentration = 0.0
            freq_centroid = 0.0
            high_freq_ratio = 0.0
        
        features.extend([
            dominant_freq, dominant_power, power_concentration, 
            freq_centroid, high_freq_ratio
        ])
        names.extend([
            'dominant_frequency', 'dominant_power', 'power_concentration',
            'frequency_centroid', 'high_freq_ratio'
        ])
        
        # Autocorrelation features
        try:
            # Calculate autocorrelation for different lags
            max_lag = min(50, len(flux) // 4)
            if max_lag > 1:
                autocorr_values = []
                for lag in range(1, max_lag):
                    if lag < len(flux):
                        corr = np.corrcoef(flux[:-lag], flux[lag:])[0, 1]
                        if not np.isnan(corr):
                            autocorr_values.append(abs(corr))
                
                if autocorr_values:
                    max_autocorr = np.max(autocorr_values)
                    autocorr_decay = autocorr_values[0] - autocorr_values[-1] if len(autocorr_values) > 1 else 0
                else:
                    max_autocorr = 0.0
                    autocorr_decay = 0.0
            else:
                max_autocorr = 0.0
                autocorr_decay = 0.0
                
        except:
            max_autocorr = 0.0
            autocorr_decay = 0.0
        
        features.extend([max_autocorr, autocorr_decay])
        names.extend(['max_autocorrelation', 'autocorr_decay'])
        
        return features, names
    
    def _detrend_flux(self, flux: np.ndarray, window_size: Optional[int] = None) -> np.ndarray:
        """Simple detrending using moving median"""
        if window_size is None:
            window_size = max(50, len(flux) // 20)
        
        # Use pandas rolling median for detrending
        flux_series = pd.Series(flux)
        trend = flux_series.rolling(window=window_size, center=True).median()
        trend = trend.bfill().ffill()
        
        return flux - trend.values
    
    def extract_batch_features(self, data_list: List[pd.DataFrame]) -> Tuple[np.ndarray, List[str]]:
        """
        Extract features from multiple light curves
        
        Args:
            data_list: List of DataFrames with light curve data
            
        Returns:
            Feature matrix and feature names
        """
        all_features = []
        
        for data in data_list:
            try:
                features = self.extract_features(data)
                all_features.append(features.flatten())
            except Exception as e:
                # If feature extraction fails, use zeros
                warnings.warn(f"Feature extraction failed: {e}")
                if hasattr(self, 'feature_names') and self.feature_names:
                    all_features.append(np.zeros(len(self.feature_names)))
                else:
                    all_features.append(np.zeros(20))  # Default feature count
        
        if not all_features:
            return np.array([]), []
        
        # Ensure all feature vectors have the same length
        max_length = max(len(f) for f in all_features)
        padded_features = []
        
        for features in all_features:
            if len(features) < max_length:
                padded = np.zeros(max_length)
                padded[:len(features)] = features
                padded_features.append(padded)
            else:
                padded_features.append(features[:max_length])
        
        return np.array(padded_features), self.feature_names
    
    def get_feature_names(self) -> List[str]:
        """Get the names of extracted features"""
        return self.feature_names.copy() if self.feature_names else []