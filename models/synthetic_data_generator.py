"""
Generate synthetic training data for exoplanet detection.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Optional
import random

class SyntheticDataGenerator:
    """Generate synthetic light curve data for training"""
    
    def __init__(self, random_seed: int = 42):
        np.random.seed(random_seed)
        random.seed(random_seed)
    
    def generate_training_dataset(self, 
                                n_samples: int = 1000,
                                planet_fraction: float = 0.3,
                                time_points: int = 1000,
                                noise_level: float = 0.001) -> Tuple[List[pd.DataFrame], np.ndarray]:
        """
        Generate a synthetic training dataset
        
        Args:
            n_samples: Number of light curves to generate
            planet_fraction: Fraction of samples that should contain planets
            time_points: Number of time points per light curve
            noise_level: Noise level to add to the data
            
        Returns:
            Tuple of (light_curves_list, labels)
        """
        n_planets = int(n_samples * planet_fraction)
        n_no_planets = n_samples - n_planets
        
        light_curves = []
        labels = []
        
        # Generate planet samples
        for i in range(n_planets):
            lc = self._generate_planet_lightcurve(time_points, noise_level)
            light_curves.append(lc)
            labels.append(1)  # Planet
        
        # Generate non-planet samples
        for i in range(n_no_planets):
            lc = self._generate_stellar_variability(time_points, noise_level)
            light_curves.append(lc)
            labels.append(0)  # No planet
        
        # Shuffle the data
        combined = list(zip(light_curves, labels))
        random.shuffle(combined)
        light_curves, labels = zip(*combined)
        
        return list(light_curves), np.array(labels)
    
    def _generate_planet_lightcurve(self, time_points: int, noise_level: float) -> pd.DataFrame:
        """Generate a light curve with planetary transits"""
        time = np.linspace(0, 10, time_points)  # 10 day observation
        
        # Base stellar flux (normalized to 1)
        flux = np.ones_like(time)
        
        # Add stellar variability
        stellar_period = np.random.uniform(0.5, 5.0)  # Stellar rotation period
        stellar_amplitude = np.random.uniform(0.001, 0.01)
        flux += stellar_amplitude * np.sin(2 * np.pi * time / stellar_period)
        
        # Add planetary transits
        planet_period = np.random.uniform(1.0, 8.0)  # Orbital period
        transit_depth = np.random.uniform(0.001, 0.02)  # Transit depth
        transit_duration = np.random.uniform(0.05, 0.3)  # Transit duration
        
        # Calculate transit times
        n_transits = int(time[-1] / planet_period) + 1
        transit_times = [i * planet_period for i in range(n_transits) if i * planet_period < time[-1]]
        
        # Add transits to the light curve
        for transit_time in transit_times:
            # Create transit shape (simplified box model)
            transit_mask = np.abs(time - transit_time) < transit_duration / 2
            flux[transit_mask] -= transit_depth
        
        # Add noise
        flux += np.random.normal(0, noise_level, len(flux))
        
        # Create flux errors
        flux_err = np.full_like(flux, noise_level)
        
        return pd.DataFrame({
            'time': time,
            'flux': flux,
            'flux_err': flux_err
        })
    
    def _generate_stellar_variability(self, time_points: int, noise_level: float) -> pd.DataFrame:
        """Generate a light curve with only stellar variability (no planets)"""
        time = np.linspace(0, 10, time_points)
        
        # Base stellar flux
        flux = np.ones_like(time)
        
        # Add multiple components of stellar variability
        n_components = np.random.randint(1, 4)
        
        for _ in range(n_components):
            period = np.random.uniform(0.1, 5.0)
            amplitude = np.random.uniform(0.0005, 0.01)
            phase = np.random.uniform(0, 2 * np.pi)
            
            flux += amplitude * np.sin(2 * np.pi * time / period + phase)
        
        # Add some random walk component (instrumental drift)
        drift_amplitude = np.random.uniform(0.0001, 0.001)
        drift = np.cumsum(np.random.normal(0, drift_amplitude, len(time)))
        drift = drift - np.mean(drift)  # Remove DC component
        flux += drift
        
        # Add noise
        flux += np.random.normal(0, noise_level, len(flux))
        
        # Create flux errors
        flux_err = np.full_like(flux, noise_level)
        
        return pd.DataFrame({
            'time': time,
            'flux': flux,
            'flux_err': flux_err
        })
    
    def generate_realistic_planet_sample(self, 
                                       time_points: int = 1000,
                                       planet_radius_ratio: float = 0.1,
                                       orbital_period: float = 3.0,
                                       noise_level: float = 0.001) -> pd.DataFrame:
        """
        Generate a realistic planet light curve with specified parameters
        
        Args:
            time_points: Number of time points
            planet_radius_ratio: Planet-to-star radius ratio
            orbital_period: Orbital period in days
            noise_level: Noise level
            
        Returns:
            DataFrame with realistic planet light curve
        """
        time = np.linspace(0, 15, time_points)  # 15 day observation
        flux = np.ones_like(time)
        
        # Transit parameters
        transit_depth = planet_radius_ratio ** 2  # Depth proportional to (Rp/Rs)^2
        transit_duration = 0.1 * orbital_period  # Simplified duration estimate
        
        # Add stellar variability
        stellar_period = np.random.uniform(1.0, 10.0)
        stellar_amplitude = np.random.uniform(0.001, 0.005)
        flux += stellar_amplitude * np.sin(2 * np.pi * time / stellar_period)
        
        # Add transits
        n_transits = int(time[-1] / orbital_period) + 1
        for i in range(n_transits):
            transit_time = i * orbital_period
            if transit_time < time[-1]:
                # More realistic transit shape (trapezoidal)
                ingress_duration = transit_duration * 0.1
                egress_duration = transit_duration * 0.1
                flat_duration = transit_duration - ingress_duration - egress_duration
                
                for j, t in enumerate(time):
                    dt = abs(t - transit_time)
                    if dt < transit_duration / 2:
                        if dt < flat_duration / 2:
                            # Flat bottom
                            flux[j] -= transit_depth
                        elif dt < (flat_duration / 2 + ingress_duration):
                            # Ingress/egress
                            fade_factor = (dt - flat_duration / 2) / ingress_duration
                            flux[j] -= transit_depth * (1 - fade_factor)
        
        # Add limb darkening effect (subtle)
        limb_darkening = 0.1 * transit_depth
        for i in range(n_transits):
            transit_time = i * orbital_period
            if transit_time < time[-1]:
                transit_mask = np.abs(time - transit_time) < transit_duration / 2
                flux[transit_mask] += limb_darkening * np.random.uniform(0.5, 1.0)
        
        # Add noise
        flux += np.random.normal(0, noise_level, len(flux))
        
        # Create realistic flux errors
        flux_err = np.full_like(flux, noise_level)
        
        return pd.DataFrame({
            'time': time,
            'flux': flux,
            'flux_err': flux_err
        })
    
    def create_labeled_dataset_from_real_data(self, 
                                            real_data: pd.DataFrame,
                                            inject_planets: bool = True,
                                            planet_probability: float = 0.5) -> Tuple[pd.DataFrame, int]:
        """
        Create labeled data by optionally injecting planets into real data
        
        Args:
            real_data: Real light curve data
            inject_planets: Whether to inject synthetic planets
            planet_probability: Probability of injecting a planet
            
        Returns:
            Tuple of (modified_data, label)
        """
        data = real_data.copy()
        
        # Clean column names
        columns = {col.strip().lower(): col for col in data.columns}
        
        if 'flux' not in columns or 'time' not in columns:
            return data, 0
        
        flux_col = columns['flux']
        time_col = columns['time']
        
        # Decide whether to inject a planet
        if inject_planets and np.random.random() < planet_probability:
            # Inject synthetic planet
            time = data[time_col].values
            flux = data[flux_col].values
            
            # Planet parameters
            orbital_period = np.random.uniform(1.0, min(8.0, (time[-1] - time[0]) / 2))
            transit_depth = np.random.uniform(0.001, 0.02)
            transit_duration = np.random.uniform(0.05, 0.2)
            
            # Add transits
            time_span = time[-1] - time[0]
            n_transits = int(time_span / orbital_period) + 1
            
            for i in range(n_transits):
                transit_time = time[0] + i * orbital_period
                if transit_time < time[-1]:
                    transit_mask = np.abs(time - transit_time) < transit_duration / 2
                    flux[transit_mask] -= transit_depth
            
            data[flux_col] = flux
            return data, 1  # Planet injected
        
        return data, 0  # No planet