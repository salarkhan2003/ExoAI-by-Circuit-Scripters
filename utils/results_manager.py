"""
Results management and export utilities for exoplanet detection platform.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import json
import base64
from datetime import datetime
import io
import plotly.graph_objects as go
import plotly.io as pio

# Optional PDF support
try:
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

class ResultsManager:
    """Manage prediction results and exports"""
    
    def __init__(self):
        self.results_history = []
        
    def add_result(self, result: Dict[str, Any]) -> None:
        """Add a prediction result to the history"""
        result['id'] = len(self.results_history)
        result['timestamp'] = datetime.now()
        self.results_history.append(result)
    
    def get_results(self, 
                   filter_classification: Optional[str] = None,
                   min_confidence: Optional[float] = None,
                   max_confidence: Optional[float] = None,
                   sort_by: str = 'timestamp',
                   ascending: bool = False) -> List[Dict[str, Any]]:
        """
        Get filtered and sorted results
        
        Args:
            filter_classification: Filter by classification ('Planet' or 'No Planet')
            min_confidence: Minimum confidence threshold
            max_confidence: Maximum confidence threshold
            sort_by: Field to sort by
            ascending: Sort order
            
        Returns:
            Filtered and sorted results list
        """
        filtered_results = self.results_history.copy()
        
        # Apply filters
        if filter_classification:
            filtered_results = [r for r in filtered_results 
                              if r.get('classification') == filter_classification]
        
        if min_confidence is not None:
            filtered_results = [r for r in filtered_results 
                              if r.get('confidence', 0) >= min_confidence]
        
        if max_confidence is not None:
            filtered_results = [r for r in filtered_results 
                              if r.get('confidence', 1) <= max_confidence]
        
        # Sort results
        if sort_by in ['timestamp', 'confidence', 'filename']:
            filtered_results.sort(
                key=lambda x: x.get(sort_by, ''), 
                reverse=not ascending
            )
        
        return filtered_results
    
    def get_summary_statistics(self) -> Dict[str, Any]:
        """Get summary statistics for all results"""
        if not self.results_history:
            return {
                'total_predictions': 0,
                'planet_detections': 0,
                'no_planet_detections': 0,
                'detection_rate': 0.0,
                'avg_confidence': 0.0,
                'confidence_std': 0.0
            }
        
        total = len(self.results_history)
        planets = sum(1 for r in self.results_history if r.get('classification') == 'Planet')
        no_planets = total - planets
        
        confidences = [r.get('confidence', 0) for r in self.results_history]
        
        return {
            'total_predictions': total,
            'planet_detections': planets,
            'no_planet_detections': no_planets,
            'detection_rate': planets / total if total > 0 else 0.0,
            'avg_confidence': np.mean(confidences) if confidences else 0.0,
            'confidence_std': np.std(confidences) if confidences else 0.0,
            'min_confidence': np.min(confidences) if confidences else 0.0,
            'max_confidence': np.max(confidences) if confidences else 0.0
        }
    
    def export_to_csv(self, results: Optional[List[Dict]] = None) -> str:
        """
        Export results to CSV format
        
        Args:
            results: Results to export (default: all results)
            
        Returns:
            CSV string
        """
        if results is None:
            results = self.results_history
        
        if not results:
            return "No results to export"
        
        # Prepare data for CSV
        export_data = []
        for result in results:
            row = {
                'filename': result.get('filename', ''),
                'classification': result.get('classification', ''),
                'confidence': result.get('confidence', 0.0),
                'model_type': result.get('model_type', ''),
                'timestamp': result.get('timestamp', '').strftime('%Y-%m-%d %H:%M:%S') if result.get('timestamp') else ''
            }
            
            # Add probabilities if available
            if 'probabilities' in result:
                probs = result['probabilities']
                row['prob_no_planet'] = probs.get('No Planet', 0.0)
                row['prob_planet'] = probs.get('Planet', 0.0)
            
            export_data.append(row)
        
        df = pd.DataFrame(export_data)
        return df.to_csv(index=False)
    
    def export_to_json(self, results: Optional[List[Dict]] = None) -> str:
        """
        Export results to JSON format
        
        Args:
            results: Results to export (default: all results)
            
        Returns:
            JSON string
        """
        if results is None:
            results = self.results_history
        
        # Convert datetime objects to strings for JSON serialization
        json_results = []
        for result in results:
            json_result = result.copy()
            if 'timestamp' in json_result and hasattr(json_result['timestamp'], 'strftime'):
                json_result['timestamp'] = json_result['timestamp'].strftime('%Y-%m-%d %H:%M:%S')
            
            # Remove non-serializable data
            if 'data' in json_result:
                del json_result['data']
            
            json_results.append(json_result)
        
        return json.dumps(json_results, indent=2)
    
    def create_detailed_report(self, results: Optional[List[Dict]] = None) -> Dict[str, Any]:
        """
        Create a detailed analysis report
        
        Args:
            results: Results to analyze (default: all results)
            
        Returns:
            Detailed report dictionary
        """
        if results is None:
            results = self.results_history
        
        if not results:
            return {'error': 'No results available for report'}
        
        # Basic statistics
        stats = self.get_summary_statistics()
        
        # Confidence distribution analysis
        confidences = [r.get('confidence', 0) for r in results]
        confidence_bins = np.histogram(confidences, bins=10)
        
        # Model performance by type
        model_performance = {}
        for result in results:
            model_type = result.get('model_type', 'unknown')
            if model_type not in model_performance:
                model_performance[model_type] = {
                    'count': 0,
                    'planet_detections': 0,
                    'avg_confidence': []
                }
            
            model_performance[model_type]['count'] += 1
            model_performance[model_type]['avg_confidence'].append(result.get('confidence', 0))
            
            if result.get('classification') == 'Planet':
                model_performance[model_type]['planet_detections'] += 1
        
        # Calculate averages
        for model_type in model_performance:
            perf = model_performance[model_type]
            perf['detection_rate'] = perf['planet_detections'] / perf['count'] if perf['count'] > 0 else 0
            perf['avg_confidence'] = np.mean(perf['avg_confidence']) if perf['avg_confidence'] else 0
        
        # Time series analysis
        timestamps = [r.get('timestamp') for r in results if r.get('timestamp')]
        if timestamps:
            time_range = max(timestamps) - min(timestamps)
            predictions_per_day = len(results) / max(time_range.days, 1)
        else:
            predictions_per_day = 0
        
        return {
            'summary_statistics': stats,
            'confidence_distribution': {
                'bins': confidence_bins[1].tolist(),
                'counts': confidence_bins[0].tolist()
            },
            'model_performance': model_performance,
            'temporal_analysis': {
                'total_time_span_days': time_range.days if timestamps else 0,
                'predictions_per_day': predictions_per_day,
                'first_prediction': min(timestamps).strftime('%Y-%m-%d %H:%M:%S') if timestamps else None,
                'last_prediction': max(timestamps).strftime('%Y-%m-%d %H:%M:%S') if timestamps else None
            }
        }
    
    def generate_pdf_report(self, results: Optional[List[Dict]] = None, 
                           include_plots: bool = True) -> bytes:
        """
        Generate a PDF report of the results
        
        Args:
            results: Results to include in report
            include_plots: Whether to include visualization plots
            
        Returns:
            PDF bytes
        """
        if not PDF_AVAILABLE:
            raise ImportError("PDF generation requires reportlab. Install with: pip install reportlab")
        
        if results is None:
            results = self.results_history
        
        # Create PDF buffer
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4)
        
        # Get styles
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            spaceAfter=30,
            textColor=colors.darkblue
        )
        
        # Build PDF content
        story = []
        
        # Title
        story.append(Paragraph("Exoplanet Detection Results Report", title_style))
        story.append(Spacer(1, 20))
        
        # Summary statistics
        stats = self.get_summary_statistics()
        story.append(Paragraph("Summary Statistics", styles['Heading2']))
        
        summary_data = [
            ['Metric', 'Value'],
            ['Total Predictions', str(stats['total_predictions'])],
            ['Planet Detections', str(stats['planet_detections'])],
            ['No Planet Detections', str(stats['no_planet_detections'])],
            ['Detection Rate', f"{stats['detection_rate']:.1%}"],
            ['Average Confidence', f"{stats['avg_confidence']:.3f}"],
            ['Confidence Std Dev', f"{stats['confidence_std']:.3f}"]
        ]
        
        summary_table = Table(summary_data)
        summary_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 14),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        story.append(summary_table)
        story.append(Spacer(1, 20))
        
        # Detailed results table
        if results:
            story.append(Paragraph("Detailed Results", styles['Heading2']))
            
            # Limit to first 20 results for PDF
            display_results = results[:20]
            
            results_data = [['Filename', 'Classification', 'Confidence', 'Timestamp']]
            for result in display_results:
                results_data.append([
                    result.get('filename', '')[:30],  # Truncate long filenames
                    result.get('classification', ''),
                    f"{result.get('confidence', 0):.3f}",
                    result.get('timestamp', '').strftime('%Y-%m-%d %H:%M') if result.get('timestamp') else ''
                ])
            
            results_table = Table(results_data)
            results_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 12),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ('FONTSIZE', (0, 1), (-1, -1), 10)
            ]))
            
            story.append(results_table)
            
            if len(results) > 20:
                story.append(Spacer(1, 10))
                story.append(Paragraph(f"Note: Showing first 20 of {len(results)} results", styles['Normal']))
        
        # Build PDF
        doc.build(story)
        buffer.seek(0)
        return buffer.getvalue()
    
    def clear_results(self) -> None:
        """Clear all results from history"""
        self.results_history.clear()
    
    def get_confidence_distribution(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get confidence distribution for plotting"""
        if not self.results_history:
            return np.array([]), np.array([])
        
        confidences = [r.get('confidence', 0) for r in self.results_history]
        return np.histogram(confidences, bins=20)
    
    def get_results_by_date(self) -> Dict[str, List[Dict]]:
        """Group results by date"""
        results_by_date = {}
        
        for result in self.results_history:
            timestamp = result.get('timestamp')
            if timestamp:
                date_key = timestamp.strftime('%Y-%m-%d')
                if date_key not in results_by_date:
                    results_by_date[date_key] = []
                results_by_date[date_key].append(result)
        
        return results_by_date
    
    def get_model_comparison(self) -> Dict[str, Dict[str, Any]]:
        """Compare performance across different models"""
        model_stats = {}
        
        for result in self.results_history:
            model_type = result.get('model_type', 'unknown')
            
            if model_type not in model_stats:
                model_stats[model_type] = {
                    'total': 0,
                    'planets': 0,
                    'confidences': []
                }
            
            model_stats[model_type]['total'] += 1
            model_stats[model_type]['confidences'].append(result.get('confidence', 0))
            
            if result.get('classification') == 'Planet':
                model_stats[model_type]['planets'] += 1
        
        # Calculate derived metrics
        for model_type in model_stats:
            stats = model_stats[model_type]
            stats['detection_rate'] = stats['planets'] / stats['total'] if stats['total'] > 0 else 0
            stats['avg_confidence'] = np.mean(stats['confidences']) if stats['confidences'] else 0
            stats['confidence_std'] = np.std(stats['confidences']) if stats['confidences'] else 0
        
        return model_stats
    
    def create_downloadable_json(self, results: Optional[List[Dict]] = None) -> str:
        """
        Create a downloadable JSON link for results
        
        Args:
            results: Results to export (default: all results)
            
        Returns:
            HTML download link
        """
        json_data = self.export_to_json(results)
        
        # Create download link
        b64 = base64.b64encode(json_data.encode()).decode()
        filename = f"exoplanet_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        href = f'<a href="data:application/json;base64,{b64}" download="{filename}">📥 Download JSON Report</a>'
        return href