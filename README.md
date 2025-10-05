# 🪐 Exoplanet Detection Platform

A cutting-edge, AI-powered web application for automated exoplanet detection from NASA light curve data. Built with Streamlit and featuring multiple machine learning models, this platform provides astronomers and researchers with professional-grade tools for discovering exoplanets.

![Platform Status](https://img.shields.io/badge/Status-Production%20Ready-brightgreen)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

## ✨ Key Features

### 🤖 **Multi-Model AI Backend**
- **CNN-LSTM with Attention**: State-of-the-art deep learning for time series analysis
- **Ensemble Models**: Random Forest, Gradient Boosting, SVM, Logistic Regression
- **Gemini AI Integration**: External AI analysis with detailed explanations
- **Synthetic Data Generation**: Create realistic training datasets

### 📊 **Advanced Data Processing**
- **Comprehensive Validation**: Automatic data quality assessment
- **Smart Preprocessing**: Normalization, outlier removal, phase folding
- **Transit Detection**: Automatic identification of planetary transit events
- **Statistical Analysis**: Complete statistical dashboard with visualizations

### 🎯 **Professional Results Interface**
- **Batch Processing**: Handle multiple files simultaneously
- **Confidence Thresholds**: Configurable classification criteria
- **Interactive Visualizations**: Plotly-powered charts with zoom/pan
- **Export Options**: CSV, JSON, and PDF reports

### 🎨 **Modern UI/UX**
- **Dark Theme**: Futuristic glassmorphism design with neon accents
- **Responsive Layout**: Works on desktop and tablet devices
- **Real-time Feedback**: Progress bars and live updates
- **Interactive Analytics**: Advanced filtering and sorting

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd exoplanet-detection-platform
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   streamlit run app.py
   ```

4. **Open your browser**
   Navigate to `http://localhost:8501`

## 📖 User Guide

### 1. 📁 Upload & Explore Data

**Supported Formats:**
- CSV files with `time`, `flux`, and optional `flux_err` columns
- NASA Kepler, TESS, and K2 mission data formats

**Sample Datasets Included:**
- **Kepler Confirmed Planet**: Real confirmed exoplanet transits
- **TESS Candidate**: Potential planetary candidates
- **Stellar Variability**: Pure stellar signals without planets
- **Synthetic Data**: AI-generated realistic light curves

**Features:**
- Automatic data validation with detailed feedback
- Interactive light curve visualization
- Statistical analysis dashboard
- Data quality scoring system

### 2. 🤖 Train AI Models

**Available Models:**
- **Random Forest**: Ensemble method with feature importance
- **Gradient Boosting**: Advanced boosting algorithm
- **Support Vector Machine**: Kernel-based classification
- **Logistic Regression**: Linear probabilistic model

**Training Options:**
- **Data Sources**: Synthetic, uploaded, or mixed datasets
- **Hyperparameter Tuning**: Interactive sliders and optimization
- **Real-time Monitoring**: Live training progress and metrics
- **Model Persistence**: Save and load trained models

### 3. 🎯 Make Predictions

**Prediction Modes:**
- **Single File**: Detailed analysis of individual light curves
- **Batch Processing**: Process multiple files with progress tracking

**Results Include:**
- Classification (Planet/No Planet) with confidence scores
- Transit detection and visualization
- Statistical feature analysis
- Model explanations and reasoning

### 4. 📊 Analyze Results

**Analytics Dashboard:**
- Summary statistics and performance metrics
- Model comparison across different algorithms
- Confidence distribution analysis
- Temporal trends and patterns

**Export Options:**
- **CSV**: Spreadsheet-compatible data export
- **JSON**: Structured data for programmatic access
- **PDF Reports**: Professional reports with charts

## 🔬 Scientific Background

### Exoplanet Detection Methods

The platform implements **transit photometry**, the most successful method for exoplanet discovery:

1. **Transit Events**: When a planet passes in front of its host star, it causes a small, periodic dimming
2. **Light Curve Analysis**: The brightness measurements over time reveal transit signatures
3. **AI Pattern Recognition**: Machine learning models identify subtle transit patterns in noisy data

### Data Sources

**NASA Missions Supported:**
- **Kepler Space Telescope**: Discovered thousands of exoplanets (2009-2018)
- **TESS (Transiting Exoplanet Survey Satellite)**: Current all-sky survey mission
- **K2 Mission**: Extended Kepler mission with different pointing strategy

### AI Model Architecture

**CNN-LSTM with Attention:**
- **Convolutional Layers**: Extract local features from time series
- **LSTM Layers**: Capture long-term temporal dependencies
- **Attention Mechanism**: Focus on important time regions
- **Feature Extraction**: 20+ statistical and transit-specific features

## 🛠️ Technical Architecture

### Backend Components
```
├── models/                 # AI model implementations
│   ├── feature_extractor.py    # Advanced feature extraction
│   ├── exoplanet_classifier.py # Multi-model classifier
│   ├── synthetic_data_generator.py # Training data generation
│   └── gemini_classifier.py    # External AI integration
├── utils/                  # Utility modules
│   ├── data_loader.py          # Data processing and validation
│   ├── visualizer.py           # Advanced visualizations
│   └── results_manager.py      # Results analytics and export
├── data/                   # Sample datasets
└── assets/                 # Styling and static files
```

### Performance Specifications
- **Data Capacity**: Handle datasets with 100,000+ data points
- **Processing Speed**: Real-time analysis and visualization
- **Model Training**: Supports datasets up to 10,000 light curves
- **Batch Processing**: Concurrent file processing with progress tracking

## 🔧 Configuration

### Environment Variables
```bash
# Optional: Gemini AI API key for external analysis
GEMINI_API_KEY=your_api_key_here
```

### Streamlit Configuration
The platform includes optimized Streamlit settings in `.streamlit/config.toml`:
- Dark theme with custom colors
- Performance optimizations
- Memory management settings

## 📊 Sample Data Details

### Kepler Confirmed Planet
- **Source**: Kepler Space Telescope
- **Target**: Confirmed exoplanet with validated transits
- **Features**: Clear periodic dimming events
- **Use Case**: Training and validation of detection algorithms

### TESS Candidate
- **Source**: TESS Mission
- **Target**: Potential planetary candidate
- **Features**: Subtle transit-like signals requiring analysis
- **Use Case**: Testing model sensitivity and false positive rejection

### Stellar Variability Only
- **Source**: Synthetic based on real stellar behavior
- **Target**: Pure stellar variability without planets
- **Features**: Natural brightness variations, spots, flares
- **Use Case**: Training models to distinguish stellar vs planetary signals

## 🤝 Contributing

We welcome contributions! Please see our contributing guidelines:

1. Fork the repository
2. Create a feature branch
3. Make your changes with tests
4. Submit a pull request

### Development Setup
```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
python -m pytest tests/

# Code formatting
black app.py models/ utils/
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **NASA** for providing open access to exoplanet data
- **Kepler/K2 and TESS teams** for revolutionary space missions
- **Streamlit community** for the amazing framework
- **Scientific community** for advancing exoplanet research

## 📞 Support

- **Issues**: Report bugs and request features via GitHub Issues
- **Documentation**: Comprehensive guides available in the `/docs` folder
- **Community**: Join discussions in GitHub Discussions

## 🔮 Future Roadmap

- [ ] **Advanced Models**: Transformer-based architectures
- [ ] **Real-time Data**: Live data feeds from TESS
- [ ] **Collaborative Features**: Multi-user analysis and sharing
- [ ] **Mobile App**: Native mobile application
- [ ] **API Endpoints**: RESTful API for programmatic access

---

**Happy exoplanet hunting! 🪐✨**

*Discover new worlds with the power of artificial intelligence.*