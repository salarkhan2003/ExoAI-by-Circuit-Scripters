"""
AI Data Assistant - Ask questions about uploaded data using AI
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Union
import io
import json
import re
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px

class AIDataAssistant:
    """AI-powered assistant for analyzing and answering questions about data"""
    
    def __init__(self):
        self.supported_formats = ['.csv', '.txt', '.xlsx', '.xls', '.json', '.tsv', '.parquet']
        self.current_data = None
        self.data_summary = None
        self.suggested_questions = [
            "What are the basic statistics of this dataset?",
            "Are there any missing values or outliers in the data?",
            "What patterns can you identify in the time series?",
            "Does this data show signs of periodic behavior?",
            "What is the data quality assessment?",
            "Can you identify potential transit events?",
            "What are the most significant features in this dataset?",
            "How does the flux vary over time?",
            "Are there any anomalies or unusual patterns?",
            "What would be the best preprocessing steps for this data?"
        ]
    
    def load_data(self, file_buffer, filename: str) -> Dict[str, Any]:
        """
        Load data from various file formats with robust handling
        
        Args:
            file_buffer: File buffer from uploaded file
            filename: Original filename with extension
            
        Returns:
            Dictionary with loading results and data info
        """
        try:
            file_extension = filename.lower().split('.')[-1]
            
            # Reset file buffer position
            file_buffer.seek(0)
            
            # Load based on file type
            if file_extension in ['csv', 'txt', 'tsv']:
                # Try different separators and encodings
                separators = [',', '\t', ';', '|']
                encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
                
                data = None
                for encoding in encodings:
                    for sep in separators:
                        try:
                            file_buffer.seek(0)
                            data = pd.read_csv(file_buffer, sep=sep, encoding=encoding, 
                                             low_memory=False, na_values=['', 'NA', 'N/A', 'null', 'NULL'],
                                             skipinitialspace=True, skip_blank_lines=True)
                            if len(data.columns) > 1 and len(data) > 0:
                                # Check if we got reasonable data
                                if not data.columns.str.contains('Unnamed').all():
                                    break
                        except Exception as e:
                            continue
                    if data is not None and len(data.columns) > 1:
                        break
                
                if data is None or len(data.columns) <= 1:
                    # Fallback: try reading as text and parsing
                    file_buffer.seek(0)
                    try:
                        content = file_buffer.read().decode('utf-8', errors='ignore')
                    except:
                        file_buffer.seek(0)
                        content = file_buffer.read().decode('latin-1', errors='ignore')
                    
                    lines = content.split('\n')
                    # Remove empty lines
                    lines = [line.strip() for line in lines if line.strip()]
                    if lines:
                        data = self._parse_text_data(lines[:10000])  # First 10000 lines
            
            elif file_extension in ['xlsx', 'xls']:
                # Excel files
                data = pd.read_excel(file_buffer, engine='openpyxl' if file_extension == 'xlsx' else 'xlrd')
            
            elif file_extension == 'json':
                # JSON files
                file_buffer.seek(0)
                json_data = json.load(file_buffer)
                data = pd.json_normalize(json_data)
            
            elif file_extension == 'parquet':
                # Parquet files
                data = pd.read_parquet(file_buffer)
            
            else:
                return {
                    'success': False,
                    'error': f'Unsupported file format: {file_extension}',
                    'supported_formats': self.supported_formats
                }
            
            if data is None or data.empty:
                return {
                    'success': False,
                    'error': 'Could not parse the file or file is empty',
                    'details': 'Please check the file format and content'
                }
            
            # Store data and generate summary
            self.current_data = data
            self.data_summary = self._generate_data_summary(data)
            
            return {
                'success': True,
                'data_shape': data.shape,
                'columns': list(data.columns),
                'data_types': data.dtypes.to_dict(),
                'summary': self.data_summary,
                'preview': data.head(10).to_dict('records')
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'Error loading file: {str(e)}',
                'details': 'Please check the file format and try again'
            }
    
    def _parse_text_data(self, lines: List[str]) -> Optional[pd.DataFrame]:
        """Parse text data with flexible formatting"""
        try:
            if not lines:
                return None
            
            # Find the most common separator
            separators = [',', '\t', ';', '|']
            sep_counts = {}
            
            # Analyze first 10 lines to determine separator
            sample_lines = lines[:min(10, len(lines))]
            for sep in separators:
                count = 0
                for line in sample_lines:
                    if line.strip():
                        count += line.count(sep)
                sep_counts[sep] = count
            
            # Choose separator with highest count, but must be > 0
            valid_seps = {k: v for k, v in sep_counts.items() if v > 0}
            if not valid_seps:
                # Try space separator as last resort
                best_sep = ' '
            else:
                best_sep = max(valid_seps, key=valid_seps.get)
            
            # Parse with best separator
            data_rows = []
            headers = None
            
            for i, line in enumerate(lines):
                if line.strip():
                    if best_sep == ' ':
                        # Special handling for space-separated data
                        parts = line.split()
                    else:
                        parts = [part.strip() for part in line.split(best_sep)]
                    
                    if not parts:
                        continue
                    
                    if headers is None:
                        headers = parts
                        # Clean headers
                        headers = [h.replace('"', '').replace("'", '') for h in headers]
                    else:
                        # Try to convert to numeric where possible
                        row = []
                        for part in parts[:len(headers)]:  # Only take as many parts as headers
                            part = part.replace('"', '').replace("'", '').strip()
                            if part:
                                try:
                                    # Try int first, then float
                                    if '.' in part or 'e' in part.lower():
                                        row.append(float(part))
                                    else:
                                        row.append(int(part))
                                except:
                                    row.append(part)
                            else:
                                row.append(None)
                        
                        if len(row) == len(headers):
                            data_rows.append(row)
            
            if headers and data_rows:
                df = pd.DataFrame(data_rows, columns=headers)
                # Remove completely empty columns
                df = df.dropna(axis=1, how='all')
                return df if not df.empty else None
            
        except Exception as e:
            print(f"Error parsing text data: {e}")
        
        return None
    
    def _generate_data_summary(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Generate comprehensive data summary"""
        summary = {
            'basic_info': {
                'rows': len(data),
                'columns': len(data.columns),
                'memory_usage_mb': data.memory_usage(deep=True).sum() / 1024**2,
                'data_types': data.dtypes.value_counts().to_dict()
            },
            'data_quality': {
                'missing_values': data.isnull().sum().to_dict(),
                'duplicate_rows': data.duplicated().sum(),
                'completeness_ratio': (1 - data.isnull().sum().sum() / (len(data) * len(data.columns)))
            },
            'numeric_summary': {},
            'categorical_summary': {},
            'time_series_info': {}
        }
        
        # Numeric columns analysis
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            summary['numeric_summary'] = {
                'columns': list(numeric_cols),
                'statistics': data[numeric_cols].describe().to_dict(),
                'correlations': data[numeric_cols].corr().to_dict() if len(numeric_cols) > 1 else {}
            }
        
        # Categorical columns analysis
        categorical_cols = data.select_dtypes(include=['object', 'category']).columns
        if len(categorical_cols) > 0:
            summary['categorical_summary'] = {
                'columns': list(categorical_cols),
                'unique_counts': {col: data[col].nunique() for col in categorical_cols},
                'most_frequent': {col: data[col].mode().iloc[0] if len(data[col].mode()) > 0 else None 
                                for col in categorical_cols}
            }
        
        # Time series detection
        time_cols = self._detect_time_columns(data)
        if time_cols:
            summary['time_series_info'] = {
                'time_columns': time_cols,
                'is_time_series': True,
                'time_range': self._get_time_range(data, time_cols[0]) if time_cols else None
            }
        
        return summary
    
    def _detect_time_columns(self, data: pd.DataFrame) -> List[str]:
        """Detect potential time columns"""
        time_cols = []
        
        for col in data.columns:
            col_lower = col.lower()
            if any(keyword in col_lower for keyword in ['time', 'date', 'timestamp', 'datetime']):
                time_cols.append(col)
            elif data[col].dtype in ['datetime64[ns]', 'datetime64']:
                time_cols.append(col)
            elif isinstance(data[col].iloc[0], str):
                # Try to parse as datetime
                try:
                    pd.to_datetime(data[col].head())
                    time_cols.append(col)
                except:
                    pass
        
        return time_cols
    
    def _get_time_range(self, data: pd.DataFrame, time_col: str) -> Dict[str, Any]:
        """Get time range information"""
        try:
            time_series = pd.to_datetime(data[time_col])
            return {
                'start': time_series.min().isoformat(),
                'end': time_series.max().isoformat(),
                'duration': str(time_series.max() - time_series.min()),
                'frequency': pd.infer_freq(time_series)
            }
        except:
            return None
    
    def ask_question(self, question: str, model_type: str = 'statistical') -> Dict[str, Any]:
        """
        Answer questions about the loaded data
        
        Args:
            question: User's question about the data
            model_type: Type of analysis ('statistical', 'pattern', 'ml')
            
        Returns:
            Dictionary with answer and supporting information
        """
        if self.current_data is None:
            return {
                'success': False,
                'error': 'No data loaded. Please upload a file first.',
                'answer': None
            }
        
        try:
            # Analyze question type and generate appropriate response
            question_lower = question.lower()
            
            # Statistical questions
            if any(keyword in question_lower for keyword in ['statistic', 'mean', 'average', 'median', 'std', 'summary']):
                return self._answer_statistical_question(question)
            
            # Missing data questions
            elif any(keyword in question_lower for keyword in ['missing', 'null', 'na', 'empty']):
                return self._answer_missing_data_question(question)
            
            # Pattern/trend questions
            elif any(keyword in question_lower for keyword in ['pattern', 'trend', 'seasonal', 'periodic']):
                return self._answer_pattern_question(question)
            
            # Outlier questions
            elif any(keyword in question_lower for keyword in ['outlier', 'anomal', 'unusual', 'extreme']):
                return self._answer_outlier_question(question)
            
            # Transit/exoplanet specific questions
            elif any(keyword in question_lower for keyword in ['transit', 'planet', 'exoplanet', 'dip']):
                return self._answer_transit_question(question)
            
            # Data quality questions
            elif any(keyword in question_lower for keyword in ['quality', 'clean', 'preprocess']):
                return self._answer_quality_question(question)
            
            # General data questions
            else:
                return self._answer_general_question(question)
                
        except Exception as e:
            return {
                'success': False,
                'error': f'Error processing question: {str(e)}',
                'answer': None
            }
    
    def _answer_statistical_question(self, question: str) -> Dict[str, Any]:
        """Answer statistical questions about the data"""
        numeric_cols = self.current_data.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            return {
                'success': True,
                'answer': "This dataset doesn't contain numeric columns for statistical analysis.",
                'details': {'message': 'No numeric data found'},
                'visualization': None
            }
        
        stats = self.current_data[numeric_cols].describe()
        
        answer = f"Here are the key statistics for your dataset:\n\n"
        answer += f"📊 **Dataset Overview:**\n"
        answer += f"- Rows: {len(self.current_data):,}\n"
        answer += f"- Numeric columns: {len(numeric_cols)}\n\n"
        
        for col in numeric_cols[:5]:  # Show first 5 columns
            answer += f"**{col}:**\n"
            answer += f"- Mean: {stats.loc['mean', col]:.6f}\n"
            answer += f"- Median: {stats.loc['50%', col]:.6f}\n"
            answer += f"- Std Dev: {stats.loc['std', col]:.6f}\n"
            answer += f"- Range: {stats.loc['min', col]:.6f} to {stats.loc['max', col]:.6f}\n\n"
        
        # Create visualization
        fig = None
        if len(numeric_cols) > 0:
            fig = px.box(self.current_data[numeric_cols], 
                        title="Statistical Distribution of Numeric Columns")
            fig.update_layout(template="plotly_dark")
        
        return {
            'success': True,
            'answer': answer,
            'details': stats.to_dict(),
            'visualization': fig
        }
    
    def _answer_missing_data_question(self, question: str) -> Dict[str, Any]:
        """Answer questions about missing data"""
        missing_data = self.current_data.isnull().sum()
        total_missing = missing_data.sum()
        
        if total_missing == 0:
            answer = "✅ Great news! Your dataset has no missing values. All data points are complete."
        else:
            missing_percent = (total_missing / (len(self.current_data) * len(self.current_data.columns))) * 100
            
            answer = f"📋 **Missing Data Analysis:**\n\n"
            answer += f"- Total missing values: {total_missing:,}\n"
            answer += f"- Percentage of dataset: {missing_percent:.2f}%\n\n"
            
            answer += "**Missing values by column:**\n"
            for col, count in missing_data[missing_data > 0].items():
                percent = (count / len(self.current_data)) * 100
                answer += f"- {col}: {count:,} ({percent:.1f}%)\n"
            
            answer += "\n**Recommendations:**\n"
            if missing_percent < 5:
                answer += "- Low missing data rate - consider removing rows with missing values\n"
            elif missing_percent < 20:
                answer += "- Moderate missing data - consider imputation methods\n"
            else:
                answer += "- High missing data rate - investigate data collection issues\n"
        
        # Create visualization
        fig = None
        if total_missing > 0:
            missing_df = missing_data[missing_data > 0].reset_index()
            missing_df.columns = ['Column', 'Missing_Count']
            
            fig = px.bar(missing_df, x='Column', y='Missing_Count',
                        title="Missing Values by Column")
            fig.update_layout(template="plotly_dark")
        
        return {
            'success': True,
            'answer': answer,
            'details': missing_data.to_dict(),
            'visualization': fig
        }
    
    def _answer_pattern_question(self, question: str) -> Dict[str, Any]:
        """Answer questions about patterns and trends"""
        numeric_cols = self.current_data.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            return {
                'success': True,
                'answer': "No numeric columns found for pattern analysis.",
                'details': {},
                'visualization': None
            }
        
        # Look for time series patterns
        time_cols = self._detect_time_columns(self.current_data)
        
        answer = "🔍 **Pattern Analysis:**\n\n"
        
        if time_cols and len(numeric_cols) > 0:
            # Time series analysis
            time_col = time_cols[0]
            value_col = numeric_cols[0]
            
            try:
                # Convert to datetime if needed
                time_data = pd.to_datetime(self.current_data[time_col])
                values = self.current_data[value_col]
                
                # Basic trend analysis
                correlation_with_time = np.corrcoef(np.arange(len(values)), values)[0, 1]
                
                if abs(correlation_with_time) > 0.3:
                    trend_direction = "increasing" if correlation_with_time > 0 else "decreasing"
                    answer += f"📈 **Trend:** Strong {trend_direction} trend detected (correlation: {correlation_with_time:.3f})\n"
                else:
                    answer += f"📊 **Trend:** No clear linear trend (correlation: {correlation_with_time:.3f})\n"
                
                # Variability analysis
                cv = values.std() / values.mean() if values.mean() != 0 else 0
                answer += f"📊 **Variability:** Coefficient of variation = {cv:.3f}\n"
                
                if cv < 0.1:
                    answer += "- Low variability (stable signal)\n"
                elif cv < 0.5:
                    answer += "- Moderate variability\n"
                else:
                    answer += "- High variability (noisy signal)\n"
                
                # Create time series plot
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=time_data, y=values, mode='lines', name=value_col))
                fig.update_layout(title=f"Time Series: {value_col}", template="plotly_dark")
                
            except:
                answer += "Could not perform time series analysis.\n"
                fig = None
        else:
            # Non-time series pattern analysis
            answer += "No time series detected. Analyzing numeric patterns:\n\n"
            
            for col in numeric_cols[:3]:
                values = self.current_data[col].dropna()
                
                # Distribution analysis
                skewness = values.skew()
                kurtosis = values.kurtosis()
                
                answer += f"**{col}:**\n"
                answer += f"- Skewness: {skewness:.3f} "
                if abs(skewness) < 0.5:
                    answer += "(approximately symmetric)\n"
                elif skewness > 0:
                    answer += "(right-skewed)\n"
                else:
                    answer += "(left-skewed)\n"
                
                answer += f"- Kurtosis: {kurtosis:.3f} "
                if abs(kurtosis) < 0.5:
                    answer += "(normal distribution)\n"
                elif kurtosis > 0:
                    answer += "(heavy-tailed)\n"
                else:
                    answer += "(light-tailed)\n"
                answer += "\n"
            
            # Create distribution plot
            fig = px.histogram(self.current_data[numeric_cols[0]], 
                             title=f"Distribution: {numeric_cols[0]}")
            fig.update_layout(template="plotly_dark")
        
        return {
            'success': True,
            'answer': answer,
            'details': {'time_columns': time_cols, 'numeric_columns': list(numeric_cols)},
            'visualization': fig
        }
    
    def _answer_outlier_question(self, question: str) -> Dict[str, Any]:
        """Answer questions about outliers and anomalies"""
        numeric_cols = self.current_data.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            return {
                'success': True,
                'answer': "No numeric columns found for outlier analysis.",
                'details': {},
                'visualization': None
            }
        
        answer = "🔍 **Outlier Analysis:**\n\n"
        outlier_summary = {}
        
        for col in numeric_cols[:5]:  # Analyze first 5 numeric columns
            values = self.current_data[col].dropna()
            
            # IQR method
            Q1 = values.quantile(0.25)
            Q3 = values.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = values[(values < lower_bound) | (values > upper_bound)]
            outlier_count = len(outliers)
            outlier_percent = (outlier_count / len(values)) * 100
            
            answer += f"**{col}:**\n"
            answer += f"- Outliers detected: {outlier_count} ({outlier_percent:.1f}%)\n"
            answer += f"- Normal range: {lower_bound:.6f} to {upper_bound:.6f}\n"
            
            if outlier_count > 0:
                answer += f"- Extreme values: {outliers.min():.6f} to {outliers.max():.6f}\n"
            
            outlier_summary[col] = {
                'count': outlier_count,
                'percentage': outlier_percent,
                'bounds': [lower_bound, upper_bound]
            }
            answer += "\n"
        
        # Overall assessment
        total_outliers = sum(info['count'] for info in outlier_summary.values())
        if total_outliers == 0:
            answer += "✅ **Assessment:** No significant outliers detected using IQR method.\n"
        elif total_outliers < len(self.current_data) * 0.05:
            answer += "⚠️ **Assessment:** Few outliers detected - likely normal variation.\n"
        else:
            answer += "🚨 **Assessment:** Many outliers detected - investigate data quality.\n"
        
        # Create box plot visualization
        fig = px.box(self.current_data[numeric_cols[:4]], 
                    title="Outlier Detection (Box Plot)")
        fig.update_layout(template="plotly_dark")
        
        return {
            'success': True,
            'answer': answer,
            'details': outlier_summary,
            'visualization': fig
        }
    
    def _answer_transit_question(self, question: str) -> Dict[str, Any]:
        """Answer exoplanet/transit specific questions"""
        # Look for flux and time columns
        flux_cols = [col for col in self.current_data.columns 
                    if 'flux' in col.lower()]
        time_cols = [col for col in self.current_data.columns 
                    if any(keyword in col.lower() for keyword in ['time', 'date'])]
        
        if not flux_cols or not time_cols:
            return {
                'success': True,
                'answer': "This doesn't appear to be light curve data. Transit analysis requires 'time' and 'flux' columns.",
                'details': {'available_columns': list(self.current_data.columns)},
                'visualization': None
            }
        
        flux_col = flux_cols[0]
        time_col = time_cols[0]
        
        flux_data = self.current_data[flux_col].dropna()
        time_data = self.current_data[time_col].dropna()
        
        answer = "🪐 **Transit Analysis:**\n\n"
        
        # Basic flux statistics
        flux_mean = flux_data.mean()
        flux_std = flux_data.std()
        flux_min = flux_data.min()
        
        # Look for significant dips
        threshold = flux_mean - 2 * flux_std
        dip_points = flux_data[flux_data < threshold]
        dip_count = len(dip_points)
        
        answer += f"📊 **Light Curve Statistics:**\n"
        answer += f"- Mean flux: {flux_mean:.6f}\n"
        answer += f"- Flux variation (std): {flux_std:.6f}\n"
        answer += f"- Minimum flux: {flux_min:.6f}\n"
        answer += f"- Significant dips (>2σ): {dip_count}\n\n"
        
        # Transit assessment
        if dip_count == 0:
            answer += "🔍 **Transit Assessment:** No significant flux dips detected.\n"
            answer += "This suggests no obvious transit signatures in the data.\n"
        elif dip_count < 5:
            answer += "⚠️ **Transit Assessment:** Few significant dips detected.\n"
            answer += "Possible noise or instrumental effects. Manual inspection recommended.\n"
        else:
            answer += "🎯 **Transit Assessment:** Multiple significant dips detected!\n"
            answer += "This could indicate potential transit events. Further analysis recommended.\n"
            
            # Calculate potential transit depth
            deepest_dip = flux_mean - flux_min
            transit_depth_ppm = deepest_dip * 1e6
            answer += f"- Deepest dip: {deepest_dip:.6f} ({transit_depth_ppm:.0f} ppm)\n"
        
        # Data quality for transit detection
        noise_level = flux_std / flux_mean if flux_mean != 0 else 0
        answer += f"\n📈 **Data Quality for Transit Detection:**\n"
        answer += f"- Noise level: {noise_level:.6f} ({noise_level*1e6:.0f} ppm)\n"
        
        if noise_level < 1e-4:
            answer += "- Excellent precision for transit detection\n"
        elif noise_level < 1e-3:
            answer += "- Good precision for large planet detection\n"
        else:
            answer += "- Limited precision - only large transits detectable\n"
        
        # Create light curve plot
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=time_data, y=flux_data, mode='lines', name='Light Curve'))
        
        # Highlight significant dips
        if dip_count > 0:
            dip_indices = flux_data < threshold
            dip_times = time_data[dip_indices]
            dip_fluxes = flux_data[dip_indices]
            fig.add_trace(go.Scatter(x=dip_times, y=dip_fluxes, mode='markers', 
                                   name='Significant Dips', marker=dict(color='red', size=8)))
        
        fig.update_layout(title="Light Curve with Transit Analysis", 
                         template="plotly_dark",
                         xaxis_title="Time",
                         yaxis_title="Flux")
        
        return {
            'success': True,
            'answer': answer,
            'details': {
                'flux_statistics': {
                    'mean': flux_mean,
                    'std': flux_std,
                    'min': flux_min,
                    'dip_count': dip_count
                }
            },
            'visualization': fig
        }
    
    def _answer_quality_question(self, question: str) -> Dict[str, Any]:
        """Answer data quality and preprocessing questions"""
        answer = "🔧 **Data Quality Assessment:**\n\n"
        
        # Basic quality metrics
        total_rows = len(self.current_data)
        total_cols = len(self.current_data.columns)
        missing_count = self.current_data.isnull().sum().sum()
        duplicate_count = self.current_data.duplicated().sum()
        
        answer += f"📊 **Overview:**\n"
        answer += f"- Dataset size: {total_rows:,} rows × {total_cols} columns\n"
        answer += f"- Missing values: {missing_count:,}\n"
        answer += f"- Duplicate rows: {duplicate_count:,}\n"
        answer += f"- Memory usage: {self.current_data.memory_usage(deep=True).sum() / 1024**2:.1f} MB\n\n"
        
        # Quality score calculation
        completeness = 1 - (missing_count / (total_rows * total_cols))
        uniqueness = 1 - (duplicate_count / total_rows)
        
        # Data type consistency
        numeric_cols = len(self.current_data.select_dtypes(include=[np.number]).columns)
        text_cols = len(self.current_data.select_dtypes(include=['object']).columns)
        
        answer += f"📈 **Quality Metrics:**\n"
        answer += f"- Completeness: {completeness:.1%}\n"
        answer += f"- Uniqueness: {uniqueness:.1%}\n"
        answer += f"- Numeric columns: {numeric_cols}\n"
        answer += f"- Text columns: {text_cols}\n\n"
        
        # Overall quality score
        quality_score = (completeness + uniqueness) / 2
        
        if quality_score > 0.9:
            answer += "✅ **Overall Quality: Excellent**\n"
            answer += "Data is ready for analysis with minimal preprocessing.\n"
        elif quality_score > 0.7:
            answer += "⚠️ **Overall Quality: Good**\n"
            answer += "Minor cleaning recommended before analysis.\n"
        else:
            answer += "🚨 **Overall Quality: Needs Improvement**\n"
            answer += "Significant preprocessing required.\n"
        
        # Preprocessing recommendations
        answer += f"\n🛠️ **Preprocessing Recommendations:**\n"
        
        if missing_count > 0:
            answer += f"- Handle {missing_count:,} missing values (imputation or removal)\n"
        
        if duplicate_count > 0:
            answer += f"- Remove {duplicate_count:,} duplicate rows\n"
        
        # Check for outliers in numeric columns
        numeric_data = self.current_data.select_dtypes(include=[np.number])
        if len(numeric_data.columns) > 0:
            outlier_counts = []
            for col in numeric_data.columns:
                Q1 = numeric_data[col].quantile(0.25)
                Q3 = numeric_data[col].quantile(0.75)
                IQR = Q3 - Q1
                outliers = numeric_data[col][(numeric_data[col] < Q1 - 1.5*IQR) | 
                                           (numeric_data[col] > Q3 + 1.5*IQR)]
                outlier_counts.append(len(outliers))
            
            total_outliers = sum(outlier_counts)
            if total_outliers > 0:
                answer += f"- Review {total_outliers:,} potential outliers\n"
        
        if numeric_cols > 0:
            answer += "- Consider normalization/standardization for numeric columns\n"
        
        # Create quality visualization
        quality_metrics = {
            'Completeness': completeness,
            'Uniqueness': uniqueness,
            'Overall Score': quality_score
        }
        
        fig = go.Figure(data=[
            go.Bar(x=list(quality_metrics.keys()), 
                   y=list(quality_metrics.values()),
                   marker_color=['green' if v > 0.8 else 'orange' if v > 0.6 else 'red' 
                               for v in quality_metrics.values()])
        ])
        fig.update_layout(title="Data Quality Metrics", 
                         template="plotly_dark",
                         yaxis_title="Score",
                         yaxis=dict(range=[0, 1]))
        
        return {
            'success': True,
            'answer': answer,
            'details': {
                'quality_score': quality_score,
                'metrics': quality_metrics,
                'recommendations': []
            },
            'visualization': fig
        }
    
    def _answer_general_question(self, question: str) -> Dict[str, Any]:
        """Answer general questions about the data"""
        answer = "📋 **General Data Overview:**\n\n"
        
        # Basic information
        answer += f"📊 **Dataset Summary:**\n"
        answer += f"- Shape: {self.current_data.shape[0]:,} rows × {self.current_data.shape[1]} columns\n"
        answer += f"- Columns: {', '.join(list(self.current_data.columns)[:10])}"
        if len(self.current_data.columns) > 10:
            answer += f" ... and {len(self.current_data.columns) - 10} more\n"
        else:
            answer += "\n"
        
        # Data types
        dtype_counts = self.current_data.dtypes.value_counts()
        answer += f"\n📈 **Data Types:**\n"
        for dtype, count in dtype_counts.items():
            answer += f"- {dtype}: {count} columns\n"
        
        # Sample data
        answer += f"\n🔍 **Sample Data (first 3 rows):**\n"
        sample_data = self.current_data.head(3).to_string()
        answer += f"```\n{sample_data}\n```\n"
        
        # Quick insights
        numeric_cols = self.current_data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            answer += f"\n💡 **Quick Insights:**\n"
            for col in numeric_cols[:3]:
                mean_val = self.current_data[col].mean()
                std_val = self.current_data[col].std()
                answer += f"- {col}: Mean = {mean_val:.6f}, Std = {std_val:.6f}\n"
        
        return {
            'success': True,
            'answer': answer,
            'details': self.data_summary,
            'visualization': None
        }
    
    def get_suggested_questions(self) -> List[str]:
        """Get list of suggested questions based on current data"""
        if self.current_data is None:
            return self.suggested_questions
        
        # Customize suggestions based on data characteristics
        custom_suggestions = []
        
        # Check if it's time series data
        time_cols = self._detect_time_columns(self.current_data)
        if time_cols:
            custom_suggestions.extend([
                "What time period does this data cover?",
                "Are there any seasonal patterns in the data?",
                "What is the sampling frequency of this time series?"
            ])
        
        # Check if it looks like light curve data
        flux_cols = [col for col in self.current_data.columns if 'flux' in col.lower()]
        if flux_cols and time_cols:
            custom_suggestions.extend([
                "Does this light curve show transit signatures?",
                "What is the noise level in this photometric data?",
                "Are there any periodic dips in the brightness?"
            ])
        
        # Add general suggestions
        custom_suggestions.extend(self.suggested_questions)
        
        return custom_suggestions[:10]  # Return top 10 suggestions