# 📖 Exoplanet Detection Platform - User Guide

Welcome to the comprehensive user guide for the Exoplanet Detection Platform! This guide will walk you through every feature and capability of the platform.

## 🎯 Table of Contents

1. [Getting Started](#getting-started)
2. [Data Upload & Exploration](#data-upload--exploration)
3. [AI Model Training](#ai-model-training)
4. [Making Predictions](#making-predictions)
5. [Results Analysis](#results-analysis)
6. [Advanced Features](#advanced-features)
7. [Troubleshooting](#troubleshooting)

## 🚀 Getting Started

### System Requirements
- **Browser**: Chrome, Firefox, Safari, or Edge (latest versions)
- **Screen Resolution**: 1024x768 minimum (1920x1080 recommended)
- **Internet Connection**: Required for initial loading

### First Launch
1. Open your web browser
2. Navigate to the platform URL
3. You'll see the main dashboard with navigation sidebar
4. The platform loads with a dark theme optimized for data analysis

### Navigation Overview
The sidebar contains six main sections:
- **🏠 Home**: Dashboard and overview
- **📁 Upload & Explore**: Data management and visualization
- **🤖 Train Model**: AI model configuration and training
- **🎯 Make Predictions**: Run predictions on test data
- **📊 Results**: Analytics and results management
- **⚙️ Settings**: Platform configuration (if available)

## 📁 Data Upload & Exploration

### Supported Data Formats

The platform accepts CSV files with the following structure:

```csv
time,flux,flux_err
0.0000,1.000245,0.000089
0.0204,1.000123,0.000091
0.0408,0.999876,0.000087
...
```

**Required Columns:**
- `time`: Time values (days, hours, or arbitrary units)
- `flux`: Normalized brightness measurements

**Optional Columns:**
- `flux_err`: Measurement uncertainties/errors

### Sample Datasets

The platform includes several sample datasets for immediate exploration:

#### 🪐 Kepler Confirmed Planet
- **Source**: Real Kepler Space Telescope data
- **Content**: Confirmed exoplanet with clear transit signatures
- **Best For**: Learning to identify planetary transits
- **Expected Result**: High confidence planet detection

#### 🔍 TESS Candidate
- **Source**: TESS mission data
- **Content**: Potential planetary candidate requiring analysis
- **Best For**: Testing model sensitivity
- **Expected Result**: Medium to high confidence detection

#### ⭐ Stellar Variability
- **Source**: Synthetic data based on real stellar behavior
- **Content**: Pure stellar variability without planets
- **Best For**: Understanding false positive sources
- **Expected Result**: No planet detection

### Data Validation Process

When you upload data, the platform automatically:

1. **Format Validation**: Checks file structure and column names
2. **Data Type Validation**: Ensures numeric data types
3. **Range Validation**: Identifies unrealistic values
4. **Quality Assessment**: Calculates overall data quality score
5. **Missing Data Detection**: Identifies gaps in the dataset
6. **Outlier Analysis**: Flags potential data quality issues

### Data Quality Metrics

The platform provides comprehensive quality metrics:

- **Completeness**: Percentage of non-missing values
- **Uniqueness**: Absence of duplicate measurements
- **Outlier Ratio**: Proportion of statistical outliers
- **Time Coverage**: Total observation timespan
- **Noise Level**: Standard deviation of flux measurements

### Interactive Visualization

Once data is loaded, you'll see:

#### Main Light Curve Plot
- **Interactive Controls**: Zoom, pan, and hover for details
- **Range Selector**: Quick navigation to different time periods
- **Transit Highlighting**: Automatic detection and marking of potential transits

#### Statistical Dashboard
- **Flux Distribution**: Histogram showing brightness distribution
- **Box Plot**: Quartile analysis with outlier identification
- **Autocorrelation**: Temporal correlation analysis
- **Power Spectrum**: Frequency domain analysis

### Data Preprocessing

The platform offers several preprocessing options:

#### Normalization
- **Purpose**: Standardize flux values around 1.0
- **Method**: Division by median flux value
- **When to Use**: Always recommended for consistent analysis

#### Outlier Removal
- **IQR Method**: Removes values beyond 1.5 × IQR from quartiles
- **Z-Score Method**: Removes values beyond specified standard deviations
- **Threshold**: Adjustable sensitivity (1.0 to 3.0)

#### Phase Folding
- **Purpose**: Align periodic signals for better visualization
- **Use Case**: When orbital period is known
- **Result**: Enhanced transit visibility

## 🤖 AI Model Training

### Available Models

The platform supports four different machine learning algorithms:

#### 1. Random Forest
- **Type**: Ensemble method
- **Strengths**: Robust, interpretable, handles mixed data types
- **Best For**: General-purpose exoplanet detection
- **Training Time**: Fast (seconds to minutes)

**Key Parameters:**
- **Number of Trees**: 10-200 (default: 100)
- **Max Depth**: 3-20 (default: 10)
- **Min Samples Split**: 2-20 (default: 5)

#### 2. Gradient Boosting
- **Type**: Sequential ensemble
- **Strengths**: High accuracy, handles complex patterns
- **Best For**: Maximizing detection performance
- **Training Time**: Moderate (minutes)

**Key Parameters:**
- **Number of Estimators**: 50-300 (default: 100)
- **Learning Rate**: 0.01-0.3 (default: 0.1)
- **Max Depth**: 3-10 (default: 6)

#### 3. Support Vector Machine (SVM)
- **Type**: Kernel-based classifier
- **Strengths**: Effective in high dimensions, memory efficient
- **Best For**: Complex decision boundaries
- **Training Time**: Slow (minutes to hours)

**Key Parameters:**
- **C (Regularization)**: 0.1-100 (default: 1.0)
- **Gamma**: scale, auto, or numeric values
- **Kernel**: RBF, polynomial, or linear

#### 4. Logistic Regression
- **Type**: Linear probabilistic model
- **Strengths**: Fast, interpretable, probabilistic output
- **Best For**: Quick baseline models
- **Training Time**: Very fast (seconds)

**Key Parameters:**
- **C (Inverse Regularization)**: 0.01-100 (default: 1.0)
- **Penalty**: L1 or L2 regularization
- **Solver**: Algorithm for optimization

### Training Data Sources

#### Synthetic Data Generation
- **Advantages**: Large datasets, controlled parameters, balanced classes
- **Sample Size**: 100-2000 light curves
- **Planet Fraction**: 10-90% (default: 30%)
- **Customization**: Adjustable noise levels, transit depths, periods

#### Uploaded Data
- **Advantages**: Real-world data, domain-specific patterns
- **Limitations**: Usually small datasets, may be unbalanced
- **Labeling**: Automatic based on transit detection

#### Mixed Training
- **Combines**: Synthetic and real data
- **Benefits**: Large dataset size with real-world validation
- **Recommended**: For production models

### Feature Extraction

The platform automatically extracts 20+ features from light curves:

#### Statistical Features
- Mean, median, standard deviation
- Skewness, kurtosis, percentiles
- Range, interquartile range
- Median absolute deviation

#### Transit-Specific Features
- Number of significant dips
- Average and maximum transit depth
- Transit width and periodicity
- Period consistency metrics

#### Periodicity Features
- Dominant frequencies
- Power spectrum characteristics
- Autocorrelation properties
- High-frequency content ratio

### Training Process

1. **Data Preparation**: Feature extraction and scaling
2. **Cross-Validation**: 5-fold validation for robust evaluation
3. **Model Training**: Algorithm-specific optimization
4. **Performance Evaluation**: Multiple metrics calculation
5. **Model Persistence**: Automatic saving for future use

### Hyperparameter Optimization

Enable automatic hyperparameter optimization for best results:

- **Grid Search**: Systematic parameter exploration
- **Cross-Validation**: Robust performance estimation
- **Best Parameters**: Automatic selection and application
- **Performance Tracking**: Detailed optimization results

## 🎯 Making Predictions

### Prediction Modes

#### Single File Analysis
- **Purpose**: Detailed analysis of individual light curves
- **Features**: Complete statistical analysis, transit detection, visualization
- **Output**: Classification, confidence, detailed explanations

#### Batch Processing
- **Purpose**: Analyze multiple files simultaneously
- **Features**: Progress tracking, parallel processing, summary statistics
- **Output**: Sortable results table, batch visualizations

### Confidence Thresholds

Adjust the confidence threshold to control classification sensitivity:

- **High Threshold (0.8+)**: Conservative, fewer false positives
- **Medium Threshold (0.5-0.8)**: Balanced approach
- **Low Threshold (<0.5)**: Liberal, catches more candidates

### Prediction Results

Each prediction includes:

#### Classification
- **Planet**: High confidence exoplanet detection
- **No Planet**: No significant planetary signal detected

#### Confidence Score
- **Range**: 0.0 to 1.0
- **Interpretation**: Model certainty in the classification
- **Color Coding**: Green (high), yellow (medium), red (low)

#### Detailed Analysis
- **Transit Detection**: Automatic identification of transit events
- **Statistical Features**: Complete feature analysis
- **Visualization**: Interactive plots with highlighted regions

### Transit Detection

The platform automatically detects potential transit events:

#### Detection Algorithm
1. **Baseline Estimation**: Moving median calculation
2. **Dip Identification**: Points below threshold detection
3. **Grouping**: Consecutive dips combined into events
4. **Validation**: Minimum duration and depth requirements

#### Transit Characteristics
- **Start/End Times**: Precise event boundaries
- **Duration**: Total transit length
- **Depth**: Maximum brightness decrease
- **Shape Analysis**: Ingress/egress characteristics

## 📊 Results Analysis

### Analytics Dashboard

The results page provides comprehensive analytics:

#### Summary Statistics
- **Total Predictions**: Number of files analyzed
- **Planet Detections**: Confirmed planet discoveries
- **Detection Rate**: Percentage of positive detections
- **Average Confidence**: Mean confidence across all predictions

#### Model Performance Comparison
When multiple models are used:
- **Side-by-side Metrics**: Accuracy, precision, recall
- **Detection Rates**: Model-specific success rates
- **Confidence Distributions**: Statistical comparisons

#### Temporal Analysis
- **Prediction Timeline**: Analysis activity over time
- **Daily Statistics**: Predictions per day
- **Trend Analysis**: Performance trends

### Interactive Visualizations

#### Confidence Distribution
- **Histogram**: Distribution of confidence scores
- **Color Coding**: Separate distributions for planets vs. non-planets
- **Statistical Overlay**: Mean, median, quartile markers

#### Model Comparison Charts
- **Box Plots**: Confidence distributions by model
- **Bar Charts**: Detection rates and accuracy metrics
- **Scatter Plots**: Confidence vs. accuracy relationships

#### Time Series Analysis
- **Daily Predictions**: Number of analyses over time
- **Success Rates**: Detection rates by date
- **Cumulative Statistics**: Running totals and averages

### Filtering and Search

Advanced filtering options:

#### Classification Filter
- **All Results**: Show everything
- **Planets Only**: Confirmed detections
- **No Planets**: Non-detections

#### Confidence Range
- **Minimum Threshold**: Lower confidence bound
- **Maximum Threshold**: Upper confidence bound
- **Dynamic Filtering**: Real-time result updates

#### Sorting Options
- **By Timestamp**: Chronological order
- **By Confidence**: Certainty ranking
- **By Filename**: Alphabetical order

### Export Capabilities

#### CSV Export
- **Content**: Tabular data with all metrics
- **Format**: Excel-compatible spreadsheet
- **Customization**: Selected columns and filtered data

#### JSON Export
- **Content**: Structured data with full details
- **Format**: Machine-readable JSON
- **Use Case**: Programmatic analysis and integration

#### PDF Reports
- **Content**: Professional report with charts and analysis
- **Sections**: Summary, detailed results, visualizations
- **Customization**: Filtered data and selected metrics

## 🔧 Advanced Features

### Gemini AI Integration

When configured with an API key:

#### Enhanced Analysis
- **Natural Language Explanations**: Detailed reasoning for classifications
- **Alternative Hypotheses**: Other possible explanations for signals
- **Data Quality Assessment**: AI-powered quality evaluation

#### Multimodal Analysis
- **Text and Data**: Combined analysis of numerical and contextual information
- **Reasoning Chains**: Step-by-step analysis explanation
- **Confidence Calibration**: AI-assisted confidence adjustment

### Synthetic Data Generation

#### Realistic Planet Signals
- **Physics-Based**: Proper transit shapes and timing
- **Limb Darkening**: Stellar atmosphere effects
- **Noise Modeling**: Realistic measurement uncertainties

#### Stellar Variability
- **Multiple Components**: Rotation, spots, flares
- **Instrumental Effects**: Systematic trends and drifts
- **Noise Characteristics**: Mission-specific noise properties

### Model Persistence

#### Automatic Saving
- **Training Results**: Complete model state preservation
- **Metadata**: Training parameters and performance metrics
- **Version Control**: Timestamped model versions

#### Model Loading
- **Quick Restoration**: Instant model availability
- **Performance Tracking**: Historical performance data
- **Comparison Tools**: Model version comparisons

## 🔧 Troubleshooting

### Common Issues

#### Data Upload Problems

**Issue**: "File format not supported"
- **Solution**: Ensure CSV format with proper column names
- **Check**: File encoding (UTF-8 recommended)
- **Verify**: Column headers match expected format

**Issue**: "Data validation failed"
- **Solution**: Review validation messages for specific issues
- **Common Causes**: Missing values, non-numeric data, unrealistic ranges
- **Fix**: Clean data or adjust validation parameters

#### Training Issues

**Issue**: "Training failed - insufficient data"
- **Solution**: Use synthetic data generation or combine datasets
- **Minimum**: At least 50 samples recommended
- **Balance**: Ensure both planet and non-planet examples

**Issue**: "Model performance is poor"
- **Solution**: Try different algorithms or hyperparameter optimization
- **Check**: Data quality and feature relevance
- **Consider**: Increasing training dataset size

#### Prediction Problems

**Issue**: "No model available for predictions"
- **Solution**: Train a model first or check model loading
- **Verify**: Model training completed successfully
- **Alternative**: Use pre-trained models if available

**Issue**: "Predictions seem unrealistic"
- **Solution**: Review training data quality and model performance
- **Check**: Confidence thresholds and validation metrics
- **Consider**: Retraining with better data

### Performance Optimization

#### Large Datasets
- **Batch Size**: Process files in smaller batches
- **Memory**: Close other browser tabs
- **Patience**: Allow time for processing

#### Slow Training
- **Algorithm Choice**: Random Forest is fastest
- **Data Size**: Reduce training samples if necessary
- **Parameters**: Use default values initially

### Browser Compatibility

#### Recommended Browsers
- **Chrome**: Best performance and compatibility
- **Firefox**: Good alternative with full features
- **Safari**: Works well on macOS
- **Edge**: Suitable for Windows users

#### Known Issues
- **Internet Explorer**: Not supported
- **Mobile Browsers**: Limited functionality
- **Ad Blockers**: May interfere with some features

### Getting Help

#### Documentation
- **User Guide**: This comprehensive guide
- **API Documentation**: For programmatic access
- **FAQ**: Frequently asked questions

#### Support Channels
- **GitHub Issues**: Bug reports and feature requests
- **Community Forum**: User discussions and tips
- **Email Support**: Direct assistance for critical issues

#### Self-Help Resources
- **Demo Script**: Automated demonstration of features
- **Sample Data**: Pre-loaded examples for testing
- **Video Tutorials**: Step-by-step visual guides

---

## 🎓 Best Practices

### Data Preparation
1. **Quality First**: Always review data validation results
2. **Preprocessing**: Apply normalization and outlier removal
3. **Sample Size**: Use at least 1000 data points per light curve
4. **Time Coverage**: Ensure sufficient observation duration

### Model Training
1. **Start Simple**: Begin with Random Forest for baseline
2. **Synthetic Data**: Use generated data for initial training
3. **Validation**: Always check cross-validation results
4. **Optimization**: Use hyperparameter tuning for best results

### Analysis Workflow
1. **Explore First**: Understand your data before training
2. **Multiple Models**: Compare different algorithms
3. **Confidence Thresholds**: Adjust based on your requirements
4. **Documentation**: Keep records of your analysis parameters

### Result Interpretation
1. **Confidence Matters**: Higher confidence = more reliable
2. **Visual Inspection**: Always examine the light curves
3. **Context**: Consider the source and quality of your data
4. **Validation**: Cross-check with known results when possible

---

*Happy exoplanet hunting! 🪐✨*