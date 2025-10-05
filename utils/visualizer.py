"""
Advanced visualization utilities for exoplanet detection platform.
"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
import streamlit as st

class LightCurveVisualizer:
    """Advanced light curve visualization with interactive features"""
    
    def __init__(self, theme: str = "dark"):
        self.theme = "plotly_dark" if theme == "dark" else "plotly_white"
        self.colors = {
            'primary': '#00d4ff',
            'secondary': '#ff00ff',
            'success': '#00ff88',
            'warning': '#ffaa00',
            'error': '#ff4444',
            'transit': '#ff6b6b'
        }
    
    def plot_light_curve(self, data: pd.DataFrame, 
                        title: str = "Light Curve",
                        highlight_transits: Optional[List[Dict]] = None,
                        show_error_bars: bool = True,
                        height: int = 500) -> go.Figure:
        """
        Create an interactive light curve plot
        
        Args:
            data: DataFrame with time and flux columns
            title: Plot title
            highlight_transits: List of transit events to highlight
            show_error_bars: Whether to show error bars if available
            height: Plot height in pixels
            
        Returns:
            Plotly figure object
        """
        fig = go.Figure()
        
        # Clean column names and find suitable columns
        columns = {col.strip().lower(): col for col in data.columns}
        
        # Smart column detection
        time_col = None
        flux_col = None
        
        # Look for time column
        for key in ['time', 'date', 'timestamp', 'bjd', 'hjd', 'mjd']:
            if key in columns:
                time_col = columns[key]
                break
        
        # Look for flux column
        for key in ['flux', 'brightness', 'magnitude', 'mag', 'intensity']:
            if key in columns:
                flux_col = columns[key]
                break
        
        # Fallback: use first two numeric columns
        if not time_col or not flux_col:
            numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
            if len(numeric_cols) >= 2:
                if not time_col:
                    time_col = numeric_cols[0]
                if not flux_col:
                    flux_col = numeric_cols[1] if numeric_cols[1] != time_col else (numeric_cols[0] if len(numeric_cols) > 2 else numeric_cols[1])
        
        if not time_col or not flux_col:
            import streamlit as st
            st.error("Cannot plot: no suitable time or flux columns found")
            return fig
        
        # time_col and flux_col are already determined above
        
        # Main light curve
        if show_error_bars and 'flux_err' in columns:
            error_col = columns['flux_err']
            fig.add_trace(go.Scatter(
                x=data[time_col],
                y=data[flux_col],
                error_y=dict(
                    type='data',
                    array=data[error_col],
                    visible=True,
                    color='rgba(0, 212, 255, 0.3)'
                ),
                mode='markers',
                marker=dict(
                    size=3,
                    color=self.colors['primary'],
                    opacity=0.7
                ),
                name='Flux with errors',
                hovertemplate='Time: %{x}<br>Flux: %{y}<br>Error: %{error_y.array}<extra></extra>'
            ))
        else:
            fig.add_trace(go.Scatter(
                x=data[time_col],
                y=data[flux_col],
                mode='lines+markers',
                line=dict(color=self.colors['primary'], width=1),
                marker=dict(size=2, color=self.colors['primary']),
                name='Flux',
                hovertemplate='Time: %{x}<br>Flux: %{y}<extra></extra>'
            ))
        
        # Highlight transit events
        if highlight_transits:
            for i, transit in enumerate(highlight_transits):
                # Add shaded region for transit
                fig.add_vrect(
                    x0=transit['start_time'],
                    x1=transit['end_time'],
                    fillcolor=self.colors['transit'],
                    opacity=0.2,
                    layer="below",
                    line_width=0,
                )
                
                # Add annotation for transit
                mid_time = (transit['start_time'] + transit['end_time']) / 2
                fig.add_annotation(
                    x=mid_time,
                    y=data[flux_col].min(),
                    text=f"Transit {i+1}<br>Depth: {transit['depth']:.4f}",
                    showarrow=True,
                    arrowhead=2,
                    arrowcolor=self.colors['transit'],
                    bgcolor=self.colors['transit'],
                    bordercolor=self.colors['transit'],
                    font=dict(color="white", size=10)
                )
        
        # Update layout
        fig.update_layout(
            title=dict(
                text=title,
                x=0.5,
                font=dict(size=20, color=self.colors['primary'])
            ),
            xaxis_title="Time",
            yaxis_title="Normalized Flux",
            template=self.theme,
            height=height,
            hovermode='x unified',
            showlegend=len(fig.data) > 1,
            margin=dict(l=50, r=50, t=80, b=50)
        )
        
        # Add range selector
        fig.update_layout(
            xaxis=dict(
                rangeselector=dict(
                    buttons=list([
                        dict(count=1, label="1d", step="day", stepmode="backward"),
                        dict(count=7, label="7d", step="day", stepmode="backward"),
                        dict(count=30, label="30d", step="day", stepmode="backward"),
                        dict(step="all")
                    ])
                ),
                rangeslider=dict(visible=True),
                type="linear"
            )
        )
        
        return fig
    
    def plot_comparison(self, raw_data: pd.DataFrame, 
                       processed_data: pd.DataFrame,
                       height: int = 600) -> go.Figure:
        """
        Create side-by-side comparison of raw vs processed data
        
        Args:
            raw_data: Original data
            processed_data: Preprocessed data
            height: Plot height
            
        Returns:
            Plotly figure with subplots
        """
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Raw Light Curve', 'Processed Light Curve'),
            vertical_spacing=0.1,
            shared_xaxes=True
        )
        
        # Clean column names
        raw_columns = {col.strip().lower(): col for col in raw_data.columns}
        proc_columns = {col.strip().lower(): col for col in processed_data.columns}
        
        if 'time' not in raw_columns or 'flux' not in raw_columns:
            return fig
        
        # Raw data
        fig.add_trace(
            go.Scatter(
                x=raw_data[raw_columns['time']],
                y=raw_data[raw_columns['flux']],
                mode='lines',
                line=dict(color=self.colors['warning'], width=1),
                name='Raw Flux',
                hovertemplate='Time: %{x}<br>Flux: %{y}<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Processed data
        if 'time' in proc_columns and 'flux' in proc_columns:
            fig.add_trace(
                go.Scatter(
                    x=processed_data[proc_columns['time']],
                    y=processed_data[proc_columns['flux']],
                    mode='lines',
                    line=dict(color=self.colors['primary'], width=1),
                    name='Processed Flux',
                    hovertemplate='Time: %{x}<br>Flux: %{y}<extra></extra>'
                ),
                row=2, col=1
            )
        
        fig.update_layout(
            title="Data Preprocessing Comparison",
            template=self.theme,
            height=height,
            showlegend=True
        )
        
        fig.update_xaxes(title_text="Time", row=2, col=1)
        fig.update_yaxes(title_text="Flux", row=1, col=1)
        fig.update_yaxes(title_text="Normalized Flux", row=2, col=1)
        
        return fig
    
    def plot_statistics_dashboard(self, data: pd.DataFrame) -> go.Figure:
        """
        Create a statistical dashboard for the light curve
        
        Args:
            data: Light curve data
            
        Returns:
            Plotly figure with statistical plots
        """
        # Clean column names
        columns = {col.strip().lower(): col for col in data.columns}
        
        if 'flux' not in columns:
            return go.Figure()
        
        flux_col = columns['flux']
        flux_values = data[flux_col].dropna()
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Flux Distribution', 'Box Plot', 'Autocorrelation', 'Power Spectrum'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Histogram
        fig.add_trace(
            go.Histogram(
                x=flux_values,
                nbinsx=50,
                name='Flux Distribution',
                marker_color=self.colors['primary'],
                opacity=0.7
            ),
            row=1, col=1
        )
        
        # Box plot
        fig.add_trace(
            go.Box(
                y=flux_values,
                name='Flux',
                marker_color=self.colors['secondary'],
                boxpoints='outliers'
            ),
            row=1, col=2
        )
        
        # Autocorrelation (simplified)
        if len(flux_values) > 50:
            lags = np.arange(1, min(100, len(flux_values)//4))
            autocorr = [np.corrcoef(flux_values[:-lag], flux_values[lag:])[0,1] for lag in lags]
            
            fig.add_trace(
                go.Scatter(
                    x=lags,
                    y=autocorr,
                    mode='lines+markers',
                    name='Autocorrelation',
                    line=dict(color=self.colors['success'])
                ),
                row=2, col=1
            )
        
        # Power spectrum (simplified)
        if len(flux_values) > 10:
            freqs = np.fft.fftfreq(len(flux_values))
            power = np.abs(np.fft.fft(flux_values - flux_values.mean()))**2
            
            # Only plot positive frequencies
            pos_mask = freqs > 0
            
            fig.add_trace(
                go.Scatter(
                    x=freqs[pos_mask],
                    y=power[pos_mask],
                    mode='lines',
                    name='Power Spectrum',
                    line=dict(color=self.colors['warning'])
                ),
                row=2, col=2
            )
        
        fig.update_layout(
            title="Statistical Analysis Dashboard",
            template=self.theme,
            height=600,
            showlegend=False
        )
        
        return fig
    
    def plot_prediction_results(self, data: pd.DataFrame, 
                              prediction: str,
                              confidence: float,
                              transits: Optional[List[Dict]] = None) -> go.Figure:
        """
        Create a plot showing prediction results with highlighted regions
        
        Args:
            data: Light curve data
            prediction: Prediction result ('Planet' or 'No Planet')
            confidence: Confidence score
            transits: Detected transit events
            
        Returns:
            Plotly figure
        """
        # Determine color based on prediction
        color = self.colors['success'] if prediction == 'Planet' else self.colors['error']
        
        fig = self.plot_light_curve(
            data, 
            title=f"Prediction: {prediction} (Confidence: {confidence:.3f})",
            highlight_transits=transits
        )
        
        # Update line color based on prediction
        fig.data[0].line.color = color
        if hasattr(fig.data[0], 'marker'):
            fig.data[0].marker.color = color
        
        # Add confidence indicator
        fig.add_annotation(
            x=0.02,
            y=0.98,
            xref="paper",
            yref="paper",
            text=f"Confidence: {confidence:.1%}",
            showarrow=False,
            bgcolor=color,
            bordercolor=color,
            font=dict(color="white", size=12),
            opacity=0.8
        )
        
        return fig
    
    def create_batch_results_plot(self, results: List[Dict]) -> go.Figure:
        """
        Create a summary plot for batch prediction results
        
        Args:
            results: List of prediction results
            
        Returns:
            Plotly figure
        """
        if not results:
            return go.Figure()
        
        # Extract data
        filenames = [r['filename'] for r in results]
        predictions = [r['classification'] for r in results]
        confidences = [r['confidence'] for r in results]
        
        # Create color mapping
        colors = [self.colors['success'] if p == 'Planet' else self.colors['error'] for p in predictions]
        
        fig = go.Figure()
        
        # Bar chart of confidences
        fig.add_trace(go.Bar(
            x=filenames,
            y=confidences,
            marker_color=colors,
            text=[f"{p}<br>{c:.3f}" for p, c in zip(predictions, confidences)],
            textposition='auto',
            hovertemplate='File: %{x}<br>Confidence: %{y}<br>Prediction: %{text}<extra></extra>'
        ))
        
        fig.update_layout(
            title="Batch Prediction Results",
            xaxis_title="Files",
            yaxis_title="Confidence Score",
            template=self.theme,
            height=400,
            xaxis_tickangle=-45
        )
        
        return fig
    
    def plot_feature_importance(self, feature_names: List[str], 
                              importance_values: List[float]) -> go.Figure:
        """
        Create a feature importance plot
        
        Args:
            feature_names: Names of features
            importance_values: Importance scores
            
        Returns:
            Plotly figure
        """
        # Sort by importance
        sorted_data = sorted(zip(feature_names, importance_values), 
                           key=lambda x: x[1], reverse=True)
        names, values = zip(*sorted_data)
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=list(values),
            y=list(names),
            orientation='h',
            marker_color=self.colors['primary'],
            hovertemplate='Feature: %{y}<br>Importance: %{x}<extra></extra>'
        ))
        
        fig.update_layout(
            title="Feature Importance",
            xaxis_title="Importance Score",
            yaxis_title="Features",
            template=self.theme,
            height=400
        )
        
        return fig