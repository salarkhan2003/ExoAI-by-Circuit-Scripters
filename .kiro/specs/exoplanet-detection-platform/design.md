# Design Document

## Overview

The Exoplanet Detection Platform is a Streamlit-based web application that provides end-to-end functionality for automated exoplanet detection from NASA light curve data. The system follows a modular architecture with clear separation between data processing, AI models, user interface, and external integrations. The platform supports multiple AI models including local CNN-LSTM with attention mechanisms and external Gemini API integration, providing users with flexible analysis options and comprehensive visualization capabilities.

## Architecture

### High-Level Architecture

```mermaid
graph TB
    subgraph "Frontend Layer"
        UI[Streamlit UI]
        VIZ[Plotly Visualizations]
        DASH[Dashboard Components]
    end
    
    subgraph "Application Layer"
        APP[Main App Controller]
        SESSION[Session Management]
        NAV[Navigation Router]
    end
    
    subgraph "Business Logic Layer"
        DATA[Data Processor]
        MODEL[Model Manager]
        PRED[Prediction Engine]
        TRAIN[Training Controller]
    end
    
    subgraph "AI Models Layer"
        CNN[CNN-LSTM-Attention]
        ENS[Ensemble Models]
        EXT[External API Handler]
    end
    
    subgraph "Data Layer"
        STORE[Model Storage]
        CACHE[Session Cache]
        EXPORT[Export Handler]
    end
    
    subgraph "External Services"
        GEMINI[Gemini API]
        NASA[NASA Data Sources]
    end
    
    UI --> APP
    VIZ --> DATA
    DASH --> SESSION
    APP --> DATA
    APP --> MODEL
    MODEL --> CNN
    MODEL --> ENS
    MODEL --> EXT
    EXT --> GEMINI
    DATA --> STORE
    PRED --> MODEL
    TRAIN --> MODEL
    EXPORT --> STORE
```

### Component Architecture

The system is organized into the following main modules:

1. **UI Components** (`ui/`) - Streamlit pages and reusable UI components
2. **Data Processing** (`data/`) - Data validation, preprocessing, and management
3. **AI Models** (`models/`) - Model implementations and training logic
4. **Core Services** (`core/`) - Business logic and orchestration
5. **Utils** (`utils/`) - Shared utilities and helpers
6. **Config** (`config/`) - Configuration management and constants

## Components and Interfaces

### 1. Data Processing Module (`data/`)

**DataLoader Class**
```python
class DataLoader:
    def validate_file(self, file_path: str) -> ValidationResult
    def load_lightcurve(self, file_path: str) -> LightCurveData
    def preprocess_data(self, data: LightCurveData, options: PreprocessingOptions) -> ProcessedData
```

**DataValidator Class**
```python
class DataValidator:
    def check_format(self, data: pd.DataFrame) -> bool
    def validate_ranges(self, data: pd.DataFrame) -> ValidationReport
    def detect_outliers(self, data: pd.DataFrame) -> OutlierReport
```

**DataPreprocessor Class**
```python
class DataPreprocessor:
    def normalize_brightness(self, data: np.ndarray) -> np.ndarray
    def remove_outliers(self, data: np.ndarray, method: str) -> np.ndarray
    def phase_fold(self, time: np.ndarray, flux: np.ndarray, period: float) -> Tuple[np.ndarray, np.ndarray]
```

### 2. AI Models Module (`models/`)

**BaseModel Interface**
```python
class BaseModel(ABC):
    @abstractmethod
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs) -> TrainingResult
    @abstractmethod
    def predict(self, X: np.ndarray) -> PredictionResult
    @abstractmethod
    def save_model(self, path: str) -> bool
    @abstractmethod
    def load_model(self, path: str) -> bool
```

**CNNLSTMAttention Class**
```python
class CNNLSTMAttention(BaseModel):
    def __init__(self, config: ModelConfig)
    def build_model(self) -> tf.keras.Model
    def get_attention_weights(self, X: np.ndarray) -> np.ndarray
    def generate_heatmap(self, X: np.ndarray, attention_weights: np.ndarray) -> PlotlyFigure
```

**EnsembleModel Class**
```python
class EnsembleModel(BaseModel):
    def add_base_model(self, model: BaseModel) -> None
    def train_ensemble(self, X: np.ndarray, y: np.ndarray) -> TrainingResult
    def predict_ensemble(self, X: np.ndarray) -> PredictionResult
```

**GeminiAPIHandler Class**
```python
class GeminiAPIHandler:
    def __init__(self, api_key: str)
    def analyze_lightcurve(self, data: np.ndarray, metadata: dict) -> APIResponse
    def handle_rate_limits(self) -> None
    def validate_response(self, response: dict) -> bool
```

### 3. Core Services Module (`core/`)

**ModelManager Class**
```python
class ModelManager:
    def register_model(self, name: str, model: BaseModel) -> None
    def get_available_models(self) -> List[str]
    def switch_model(self, model_name: str) -> bool
    def get_current_model(self) -> BaseModel
```

**PredictionEngine Class**
```python
class PredictionEngine:
    def single_prediction(self, data: np.ndarray, model_name: str) -> PredictionResult
    def batch_prediction(self, file_paths: List[str], model_name: str) -> BatchResult
    def generate_report(self, results: List[PredictionResult]) -> Report
```

**TrainingController Class**
```python
class TrainingController:
    def start_training(self, model_name: str, params: TrainingParams) -> TrainingSession
    def monitor_progress(self, session_id: str) -> TrainingProgress
    def pause_training(self, session_id: str) -> bool
    def resume_training(self, session_id: str) -> bool
```

### 4. UI Components Module (`ui/`)

**Page Classes**
- `HomePage` - Dashboard and overview
- `UploadPage` - Data upload and exploration
- `TrainingPage` - Model training interface
- `PredictionPage` - Prediction and results
- `ModelSelectionPage` - Model management
- `SettingsPage` - Configuration and preferences

**Reusable Components**
- `PlotlyChart` - Interactive plotting wrapper
- `ProgressBar` - Training progress visualization
- `ResultsTable` - Sortable/filterable results display
- `FileUploader` - Enhanced file upload component
- `HyperparameterTuner` - Parameter adjustment interface

## Data Models

### Core Data Structures

```python
@dataclass
class LightCurveData:
    time: np.ndarray
    flux: np.ndarray
    flux_err: Optional[np.ndarray]
    metadata: Dict[str, Any]
    source: str  # 'kepler', 'tess', 'k2'

@dataclass
class PredictionResult:
    classification: str  # 'planet', 'candidate', 'false_positive'
    confidence: float
    attention_weights: Optional[np.ndarray]
    affected_regions: List[Tuple[float, float]]
    model_used: str
    timestamp: datetime

@dataclass
class TrainingProgress:
    epoch: int
    loss: float
    accuracy: float
    val_loss: float
    val_accuracy: float
    elapsed_time: float
    estimated_remaining: float

@dataclass
class ModelConfig:
    name: str
    architecture: Dict[str, Any]
    hyperparameters: Dict[str, Any]
    preprocessing_options: Dict[str, Any]
    version: str
```

### Database Schema (SQLite for simplicity)

```sql
-- Training Sessions
CREATE TABLE training_sessions (
    id TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    start_time TIMESTAMP,
    end_time TIMESTAMP,
    status TEXT,
    hyperparameters JSON,
    final_metrics JSON
);

-- Predictions
CREATE TABLE predictions (
    id TEXT PRIMARY KEY,
    file_name TEXT,
    model_name TEXT,
    classification TEXT,
    confidence REAL,
    timestamp TIMESTAMP,
    user_feedback TEXT
);

-- User Feedback
CREATE TABLE feedback (
    id TEXT PRIMARY KEY,
    prediction_id TEXT,
    accuracy_rating INTEGER,
    comments TEXT,
    timestamp TIMESTAMP,
    FOREIGN KEY (prediction_id) REFERENCES predictions(id)
);
```

## Error Handling

### Error Categories and Handling Strategy

1. **Data Validation Errors**
   - File format issues: Clear error messages with format requirements
   - Data quality issues: Warnings with suggested fixes
   - Missing data: Options for interpolation or exclusion

2. **Model Errors**
   - Training failures: Checkpoint recovery and parameter suggestions
   - Prediction errors: Fallback to alternative models
   - Memory issues: Batch size reduction and optimization tips

3. **API Errors**
   - Gemini API failures: Rate limiting, retry logic, fallback messages
   - Network issues: Offline mode suggestions and cached results
   - Authentication errors: Clear setup instructions

4. **UI/UX Errors**
   - Upload failures: Progress indication and retry options
   - Session timeouts: Auto-save and recovery mechanisms
   - Browser compatibility: Graceful degradation and warnings

### Error Handling Implementation

```python
class ErrorHandler:
    def handle_data_error(self, error: DataError) -> ErrorResponse
    def handle_model_error(self, error: ModelError) -> ErrorResponse
    def handle_api_error(self, error: APIError) -> ErrorResponse
    def log_error(self, error: Exception, context: Dict) -> None
    def get_user_friendly_message(self, error: Exception) -> str
```

## Testing Strategy

### Unit Testing
- **Data Processing**: Test validation, preprocessing, and transformation functions
- **Model Components**: Test individual model methods and training logic
- **API Handlers**: Mock external API calls and test error scenarios
- **Utilities**: Test helper functions and configuration management

### Integration Testing
- **End-to-End Workflows**: Test complete user journeys from upload to prediction
- **Model Pipeline**: Test data flow through preprocessing, training, and prediction
- **UI Components**: Test Streamlit component interactions and state management
- **External Integrations**: Test Gemini API integration with real and mock data

### Performance Testing
- **Large Dataset Handling**: Test with datasets >100k rows
- **Model Training Speed**: Benchmark training times across different configurations
- **Memory Usage**: Monitor memory consumption during batch processing
- **Concurrent Users**: Test multi-user scenarios and session isolation

### Testing Framework Structure

```python
# tests/
├── unit/
│   ├── test_data_processing.py
│   ├── test_models.py
│   ├── test_api_handlers.py
│   └── test_utils.py
├── integration/
│   ├── test_workflows.py
│   ├── test_model_pipeline.py
│   └── test_ui_components.py
├── performance/
│   ├── test_large_datasets.py
│   ├── test_training_speed.py
│   └── test_memory_usage.py
└── fixtures/
    ├── sample_lightcurves/
    └── mock_responses/
```

### Continuous Integration
- Automated testing on pull requests
- Performance regression detection
- Code quality checks (linting, type checking)
- Security vulnerability scanning
- Documentation generation and validation

## Security Considerations

### API Key Management
- Environment variable storage only
- No hardcoded keys in source code
- Secure key rotation procedures
- Development vs production key separation

### Data Privacy
- No persistent storage of user data without consent
- Anonymous feedback collection
- Secure file upload handling
- Session data cleanup

### Input Validation
- File type and size restrictions
- SQL injection prevention
- XSS protection in user inputs
- Rate limiting for API calls

## Deployment Architecture

### Local Development
```bash
# Development setup
pip install -r requirements.txt
export GEMINI_API_KEY="your_key_here"
streamlit run app.py
```

### Production Deployment Options

**Streamlit Cloud**
- Direct GitHub integration
- Environment variable management
- Automatic SSL certificates
- Built-in monitoring

**Heroku**
- Procfile configuration
- Add-on integrations
- Scaling capabilities
- Log aggregation

**Docker Container**
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py"]
```

### Performance Optimization
- Model caching strategies
- Session state management
- Lazy loading of components
- CDN integration for static assets
- Database connection pooling