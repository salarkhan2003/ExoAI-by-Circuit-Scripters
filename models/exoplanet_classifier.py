"""
Enhanced exoplanet classification models.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib
import os
from datetime import datetime
import json

class ExoplanetClassifier:
    """Enhanced exoplanet classifier with multiple model options"""
    
    def __init__(self, model_type: str = 'random_forest'):
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_names = []
        self.training_history = []
        self.model_params = {}
        
        # Initialize model based on type
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the specified model type"""
        if self.model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == 'gradient_boosting':
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42
            )
        elif self.model_type == 'svm':
            self.model = SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                probability=True,
                random_state=42
            )
        elif self.model_type == 'logistic_regression':
            self.model = LogisticRegression(
                C=1.0,
                max_iter=1000,
                random_state=42
            )
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
    
    def set_hyperparameters(self, **params):
        """Set hyperparameters for the model"""
        self.model_params.update(params)
        
        # Update model with new parameters
        if self.model_type == 'random_forest':
            valid_params = {k: v for k, v in params.items() 
                          if k in ['n_estimators', 'max_depth', 'min_samples_split', 
                                 'min_samples_leaf', 'max_features']}
            self.model.set_params(**valid_params)
            
        elif self.model_type == 'gradient_boosting':
            valid_params = {k: v for k, v in params.items() 
                          if k in ['n_estimators', 'learning_rate', 'max_depth', 
                                 'min_samples_split', 'min_samples_leaf']}
            self.model.set_params(**valid_params)
            
        elif self.model_type == 'svm':
            valid_params = {k: v for k, v in params.items() 
                          if k in ['C', 'gamma', 'kernel']}
            self.model.set_params(**valid_params)
            
        elif self.model_type == 'logistic_regression':
            valid_params = {k: v for k, v in params.items() 
                          if k in ['C', 'penalty', 'solver']}
            self.model.set_params(**valid_params)
    
    def train(self, X: np.ndarray, y: np.ndarray, 
              feature_names: Optional[List[str]] = None,
              validation_split: float = 0.2) -> Dict[str, Any]:
        """
        Train the exoplanet classifier
        
        Args:
            X: Feature matrix
            y: Target labels
            feature_names: Names of features
            validation_split: Fraction of data for validation
            
        Returns:
            Training results dictionary
        """
        if len(X) == 0 or len(y) == 0:
            raise ValueError("Training data is empty")
        
        if len(X) != len(y):
            raise ValueError("Feature matrix and labels must have same length")
        
        # Store feature names
        self.feature_names = feature_names or [f'feature_{i}' for i in range(X.shape[1])]
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Perform cross-validation
        cv_scores = cross_val_score(self.model, X_scaled, y, cv=5, scoring='accuracy')
        
        # Train final model
        self.model.fit(X_scaled, y)
        self.is_trained = True
        
        # Calculate training metrics
        y_pred = self.model.predict(X_scaled)
        y_pred_proba = self.model.predict_proba(X_scaled)
        
        # Store training results
        training_result = {
            'timestamp': datetime.now(),
            'model_type': self.model_type,
            'n_samples': len(X),
            'n_features': X.shape[1],
            'cv_mean_accuracy': cv_scores.mean(),
            'cv_std_accuracy': cv_scores.std(),
            'training_accuracy': self.model.score(X_scaled, y),
            'feature_names': self.feature_names.copy(),
            'model_params': self.model_params.copy()
        }
        
        # Add AUC score if binary classification
        if len(np.unique(y)) == 2:
            training_result['auc_score'] = roc_auc_score(y, y_pred_proba[:, 1])
        
        # Add feature importance if available
        if hasattr(self.model, 'feature_importances_'):
            training_result['feature_importance'] = dict(zip(
                self.feature_names, 
                self.model.feature_importances_
            ))
        
        self.training_history.append(training_result)
        
        return training_result
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions on new data
        
        Args:
            X: Feature matrix
            
        Returns:
            Tuple of (predictions, probabilities)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        probabilities = self.model.predict_proba(X_scaled)
        
        return predictions, probabilities
    
    def predict_single(self, features: np.ndarray) -> Dict[str, Any]:
        """
        Make prediction on a single sample
        
        Args:
            features: Feature vector
            
        Returns:
            Prediction result dictionary
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        predictions, probabilities = self.predict(features)
        
        result = {
            'prediction': int(predictions[0]),
            'prediction_label': 'Planet' if predictions[0] == 1 else 'No Planet',
            'confidence': float(probabilities[0].max()),
            'probabilities': {
                'No Planet': float(probabilities[0][0]),
                'Planet': float(probabilities[0][1]) if probabilities.shape[1] > 1 else 0.0
            }
        }
        
        return result
    
    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Get feature importance if available"""
        if not self.is_trained or not hasattr(self.model, 'feature_importances_'):
            return None
        
        return dict(zip(self.feature_names, self.model.feature_importances_))
    
    def optimize_hyperparameters(self, X: np.ndarray, y: np.ndarray, 
                                cv_folds: int = 5) -> Dict[str, Any]:
        """
        Optimize hyperparameters using grid search
        
        Args:
            X: Feature matrix
            y: Target labels
            cv_folds: Number of cross-validation folds
            
        Returns:
            Optimization results
        """
        X_scaled = self.scaler.fit_transform(X)
        
        # Define parameter grids for different models
        param_grids = {
            'random_forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'gradient_boosting': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 6, 9],
                'min_samples_split': [2, 5, 10]
            },
            'svm': {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
                'kernel': ['rbf', 'poly']
            },
            'logistic_regression': {
                'C': [0.01, 0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            }
        }
        
        param_grid = param_grids.get(self.model_type, {})
        
        if not param_grid:
            return {'message': f'No parameter grid defined for {self.model_type}'}
        
        # Perform grid search
        grid_search = GridSearchCV(
            self.model, 
            param_grid, 
            cv=cv_folds, 
            scoring='accuracy',
            n_jobs=-1
        )
        
        grid_search.fit(X_scaled, y)
        
        # Update model with best parameters
        self.model = grid_search.best_estimator_
        self.model_params.update(grid_search.best_params_)
        self.is_trained = True
        
        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_
        }
    
    def save_model(self, filepath: str) -> bool:
        """Save the trained model to disk"""
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        
        try:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            # Save model and metadata
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'model_type': self.model_type,
                'feature_names': self.feature_names,
                'training_history': self.training_history,
                'model_params': self.model_params,
                'is_trained': self.is_trained
            }
            
            joblib.dump(model_data, filepath)
            return True
            
        except Exception as e:
            print(f"Error saving model: {e}")
            return False
    
    def load_model(self, filepath: str) -> bool:
        """Load a trained model from disk"""
        try:
            model_data = joblib.load(filepath)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.model_type = model_data['model_type']
            self.feature_names = model_data['feature_names']
            self.training_history = model_data.get('training_history', [])
            self.model_params = model_data.get('model_params', {})
            self.is_trained = model_data['is_trained']
            
            return True
            
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current model"""
        info = {
            'model_type': self.model_type,
            'is_trained': self.is_trained,
            'n_features': len(self.feature_names),
            'feature_names': self.feature_names.copy(),
            'model_params': self.model_params.copy()
        }
        
        if self.training_history:
            latest_training = self.training_history[-1]
            info.update({
                'last_training_accuracy': latest_training.get('training_accuracy'),
                'last_cv_accuracy': latest_training.get('cv_mean_accuracy'),
                'last_training_date': latest_training.get('timestamp')
            })
        
        return info
    
    def evaluate_model(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate model performance on test data
        
        Args:
            X_test: Test feature matrix
            y_test: Test labels
            
        Returns:
            Evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        X_test_scaled = self.scaler.transform(X_test)
        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)
        
        # Calculate metrics
        accuracy = self.model.score(X_test_scaled, y_test)
        
        # Classification report
        class_report = classification_report(y_test, y_pred, output_dict=True)
        
        # Confusion matrix
        conf_matrix = confusion_matrix(y_test, y_pred)
        
        results = {
            'accuracy': accuracy,
            'classification_report': class_report,
            'confusion_matrix': conf_matrix.tolist(),
            'n_test_samples': len(X_test)
        }
        
        # Add AUC if binary classification
        if len(np.unique(y_test)) == 2:
            results['auc_score'] = roc_auc_score(y_test, y_pred_proba[:, 1])
        
        return results