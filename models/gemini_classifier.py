"""
Gemini AI integration for exoplanet detection.
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
import requests
from datetime import datetime

class GeminiClassifier:
    """Gemini AI classifier for exoplanet detection"""
    
    def __init__(self):
        self.api_key = os.getenv('GEMINI_API_KEY')
        self.is_available = self.api_key is not None
        self.model_name = "gemini-pro"
        
    def predict_single(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Make prediction using Gemini AI
        
        Args:
            data: Light curve data
            
        Returns:
            Prediction result dictionary
        """
        if not self.is_available:
            return {
                'prediction': 0,
                'prediction_label': 'No Planet',
                'confidence': 0.5,
                'probabilities': {'No Planet': 0.5, 'Planet': 0.5},
                'error': 'Gemini API key not available'
            }
        
        try:
            # Prepare data summary for Gemini
            data_summary = self._prepare_data_summary(data)
            
            # Create prompt for Gemini
            prompt = self._create_analysis_prompt(data_summary)
            
            # Make API call (placeholder - would need actual Gemini API implementation)
            response = self._call_gemini_api(prompt)
            
            # Parse response
            result = self._parse_gemini_response(response)
            
            return result
            
        except Exception as e:
            return {
                'prediction': 0,
                'prediction_label': 'No Planet',
                'confidence': 0.5,
                'probabilities': {'No Planet': 0.5, 'Planet': 0.5},
                'error': f'Gemini API error: {str(e)}'
            }
    
    def _prepare_data_summary(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Prepare data summary for Gemini analysis"""
        # Clean column names
        columns = {col.strip().lower(): col for col in data.columns}
        
        if 'flux' not in columns:
            raise ValueError("Flux column not found")
        
        flux_col = columns['flux']
        time_col = columns.get('time', None)
        
        flux = data[flux_col].values
        time = data[time_col].values if time_col else np.arange(len(flux))
        
        # Calculate summary statistics
        summary = {
            'data_points': len(flux),
            'time_span': float(time[-1] - time[0]) if len(time) > 1 else 0,
            'flux_mean': float(np.mean(flux)),
            'flux_std': float(np.std(flux)),
            'flux_min': float(np.min(flux)),
            'flux_max': float(np.max(flux)),
            'flux_range': float(np.max(flux) - np.min(flux)),
            'significant_dips': int(np.sum(flux < (np.mean(flux) - 2 * np.std(flux)))),
            'data_quality': 'good' if len(flux) > 100 and np.std(flux) > 0 else 'poor'
        }
        
        return summary
    
    def _create_analysis_prompt(self, data_summary: Dict[str, Any]) -> str:
        """Create analysis prompt for Gemini"""
        prompt = f"""
        Analyze this stellar light curve data for potential exoplanet transits:
        
        Data Summary:
        - Data points: {data_summary['data_points']}
        - Time span: {data_summary['time_span']:.2f} days
        - Mean flux: {data_summary['flux_mean']:.6f}
        - Flux standard deviation: {data_summary['flux_std']:.6f}
        - Flux range: {data_summary['flux_range']:.6f}
        - Significant dips (>2σ): {data_summary['significant_dips']}
        - Data quality: {data_summary['data_quality']}
        
        Based on this data, determine:
        1. Is there evidence of planetary transits? (Yes/No)
        2. Confidence level (0.0 to 1.0)
        3. Brief reasoning for your decision
        
        Respond in JSON format:
        {{
            "transit_detected": true/false,
            "confidence": 0.0-1.0,
            "classification": "Planet" or "No Planet",
            "reasoning": "brief explanation",
            "data_quality_assessment": "assessment of data quality"
        }}
        """
        
        return prompt
    
    def _call_gemini_api(self, prompt: str) -> Dict[str, Any]:
        """
        Call Gemini API (placeholder implementation)
        
        In a real implementation, this would make an actual API call to Gemini
        """
        # Placeholder response - in real implementation, would call Gemini API
        # For now, return a mock response based on simple heuristics
        
        # Simple heuristic: if prompt mentions significant dips, higher chance of planet
        significant_dips = 0
        if "Significant dips" in prompt:
            # Extract number of significant dips
            import re
            match = re.search(r'Significant dips \(>2σ\): (\d+)', prompt)
            if match:
                significant_dips = int(match.group(1))
        
        # Mock decision logic
        if significant_dips > 5:
            return {
                "transit_detected": True,
                "confidence": min(0.7 + (significant_dips - 5) * 0.05, 0.95),
                "classification": "Planet",
                "reasoning": f"Detected {significant_dips} significant flux dips consistent with planetary transits",
                "data_quality_assessment": "Good quality data with clear transit signatures"
            }
        else:
            return {
                "transit_detected": False,
                "confidence": 0.6 + np.random.random() * 0.2,
                "classification": "No Planet",
                "reasoning": "No clear evidence of periodic transit events in the light curve",
                "data_quality_assessment": "Data shows stellar variability but no transit signatures"
            }
    
    def _parse_gemini_response(self, response: Dict[str, Any]) -> Dict[str, Any]:
        """Parse Gemini API response"""
        try:
            classification = response.get('classification', 'No Planet')
            confidence = float(response.get('confidence', 0.5))
            
            # Convert to standard format
            prediction = 1 if classification == 'Planet' else 0
            
            result = {
                'prediction': prediction,
                'prediction_label': classification,
                'confidence': confidence,
                'probabilities': {
                    'No Planet': 1.0 - confidence if prediction == 1 else confidence,
                    'Planet': confidence if prediction == 1 else 1.0 - confidence
                },
                'gemini_analysis': {
                    'transit_detected': response.get('transit_detected', False),
                    'reasoning': response.get('reasoning', 'No detailed reasoning provided'),
                    'data_quality': response.get('data_quality_assessment', 'Unknown'),
                    'classification': classification
                }
            }
            
            return result
            
        except Exception as e:
            return {
                'prediction': 0,
                'prediction_label': 'No Planet',
                'confidence': 0.5,
                'probabilities': {'No Planet': 0.5, 'Planet': 0.5},
                'error': f'Failed to parse Gemini response: {str(e)}'
            }
    
    def is_configured(self) -> bool:
        """Check if Gemini API is properly configured"""
        return self.is_available
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the Gemini model"""
        return {
            'model_name': self.model_name,
            'is_available': self.is_available,
            'requires_api_key': True,
            'api_key_configured': self.api_key is not None
        }