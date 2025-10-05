#!/usr/bin/env python3
"""
Exoplanet Detection Platform - Demo Script
Automated demonstration of platform capabilities
"""

import pandas as pd
import numpy as np
import sys
import os
import time
from datetime import datetime

# Add project modules to path
sys.path.append('utils')
sys.path.append('models')

from data_loader import DataLoader
from feature_extractor import FeatureExtractor
from exoplanet_classifier import ExoplanetClassifier
from synthetic_data_generator import SyntheticDataGenerator
from results_manager import ResultsManager

class ExoplanetDetectionDemo:
    """Automated demo of the exoplanet detection platform"""
    
    def __init__(self):
        self.data_loader = DataLoader()
        self.feature_extractor = FeatureExtractor()
        self.classifier = ExoplanetClassifier('random_forest')
        self.synthetic_generator = SyntheticDataGenerator()
        self.results_manager = ResultsManager()
        
        print("🪐 Exoplanet Detection Platform - Demo Script")
        print("=" * 50)
    
    def run_complete_demo(self):
        """Run complete demonstration of all features"""
        print("\n🚀 Starting Complete Demo...")
        
        # Step 1: Load and validate sample data
        self.demo_data_loading()
        
        # Step 2: Generate synthetic training data
        self.demo_synthetic_data_generation()
        
        # Step 3: Train AI model
        self.demo_model_training()
        
        # Step 4: Make predictions
        self.demo_predictions()
        
        # Step 5: Generate reports
        self.demo_results_analysis()
        
        print("\n✅ Demo completed successfully!")
        print("🎯 Ready for live demonstration!")
    
    def demo_data_loading(self):
        """Demonstrate data loading and validation"""
        print("\n📁 Step 1: Data Loading & Validation")
        print("-" * 30)
        
        sample_files = [
            "data/kepler_confirmed_planet.csv",
            "data/tess_candidate.csv",
            "data/stellar_variability_only.csv"
        ]
        
        for file_path in sample_files:
            if os.path.exists(file_path):
                print(f"Loading {file_path}...")
                
                data, validation = self.data_loader.load_lightcurve(file_path)
                quality = self.data_loader.get_data_quality_metrics(data)
                
                print(f"  ✅ Loaded: {len(data)} data points")
                print(f"  📊 Quality Score: {self.calculate_quality_score(quality):.2f}")
                print(f"  🔍 Validation: {'✅ Passed' if validation.is_valid else '❌ Issues found'}")
                
                if validation.warnings:
                    print(f"  ⚠️  Warnings: {len(validation.warnings)}")
                
                time.sleep(0.5)
            else:
                print(f"  ❌ File not found: {file_path}")
    
    def demo_synthetic_data_generation(self):
        """Demonstrate synthetic data generation"""
        print("\n🎲 Step 2: Synthetic Data Generation")
        print("-" * 35)
        
        print("Generating synthetic training dataset...")
        
        light_curves, labels = self.synthetic_generator.generate_training_dataset(
            n_samples=100,
            planet_fraction=0.3,
            time_points=500
        )
        
        planet_count = np.sum(labels)
        no_planet_count = len(labels) - planet_count
        
        print(f"  ✅ Generated {len(light_curves)} light curves")
        print(f"  🪐 Planets: {planet_count}")
        print(f"  ⭐ No Planets: {no_planet_count}")
        print(f"  📊 Planet Fraction: {planet_count/len(labels):.1%}")
        
        # Store for training
        self.training_data = light_curves
        self.training_labels = labels
    
    def demo_model_training(self):
        """Demonstrate model training"""
        print("\n🤖 Step 3: AI Model Training")
        print("-" * 28)
        
        print("Extracting features from training data...")
        
        # Extract features
        all_features = []
        for lc in self.training_data:
            try:
                features = self.feature_extractor.extract_features(lc)
                all_features.append(features.flatten())
            except:
                continue
        
        if not all_features:
            print("  ❌ Feature extraction failed")
            return
        
        X = np.array(all_features)
        y = self.training_labels[:len(all_features)]
        
        print(f"  📊 Features extracted: {X.shape[1]} features from {len(X)} samples")
        
        # Train model
        print("Training Random Forest classifier...")
        
        training_results = self.classifier.train(
            X, y, 
            feature_names=self.feature_extractor.get_feature_names()
        )
        
        print(f"  ✅ Training completed!")
        print(f"  🎯 Training Accuracy: {training_results['training_accuracy']:.3f}")
        print(f"  📈 CV Accuracy: {training_results['cv_mean_accuracy']:.3f} ± {training_results['cv_std_accuracy']:.3f}")
        
        if 'auc_score' in training_results:
            print(f"  📊 AUC Score: {training_results['auc_score']:.3f}")
    
    def demo_predictions(self):
        """Demonstrate prediction capabilities"""
        print("\n🎯 Step 4: Making Predictions")
        print("-" * 27)
        
        test_files = [
            "data/kepler_confirmed_planet.csv",
            "data/tess_candidate.csv",
            "data/stellar_variability_only.csv"
        ]
        
        predictions = []
        
        for file_path in test_files:
            if os.path.exists(file_path):
                print(f"Analyzing {os.path.basename(file_path)}...")
                
                # Load data
                data, validation = self.data_loader.load_lightcurve(file_path)
                
                if not validation.is_valid:
                    print(f"  ❌ Validation failed")
                    continue
                
                # Preprocess
                processed_data = self.data_loader.preprocess_data(data)
                
                # Extract features
                features = self.feature_extractor.extract_features(processed_data)
                
                # Make prediction
                result = self.classifier.predict_single(features)
                
                # Store result
                prediction_result = {
                    'filename': os.path.basename(file_path),
                    'classification': result['prediction_label'],
                    'confidence': result['confidence'],
                    'timestamp': datetime.now(),
                    'model_type': self.classifier.model_type
                }
                
                predictions.append(prediction_result)
                self.results_manager.add_result(prediction_result)
                
                # Display result
                classification = result['prediction_label']
                confidence = result['confidence']
                
                status_icon = "🪐" if classification == "Planet" else "⭐"
                confidence_color = "🟢" if confidence > 0.8 else "🟡" if confidence > 0.6 else "🔴"
                
                print(f"  {status_icon} Classification: {classification}")
                print(f"  {confidence_color} Confidence: {confidence:.3f}")
                
                time.sleep(0.5)
        
        print(f"\n📊 Processed {len(predictions)} files")
    
    def demo_results_analysis(self):
        """Demonstrate results analysis and reporting"""
        print("\n📊 Step 5: Results Analysis")
        print("-" * 25)
        
        # Get summary statistics
        stats = self.results_manager.get_summary_statistics()
        
        print("Summary Statistics:")
        print(f"  📈 Total Predictions: {stats['total_predictions']}")
        print(f"  🪐 Planets Detected: {stats['planet_detections']}")
        print(f"  📊 Detection Rate: {stats['detection_rate']:.1%}")
        print(f"  🎯 Average Confidence: {stats['avg_confidence']:.3f}")
        
        # Generate detailed report
        print("\nGenerating detailed analysis report...")
        
        report = self.results_manager.create_detailed_report()
        
        if 'error' not in report:
            print("  ✅ Detailed report generated")
            
            # Model performance
            if report['model_performance']:
                print("  🤖 Model Performance Analysis: ✅")
            
            # Temporal analysis
            temporal = report['temporal_analysis']
            if temporal['total_time_span_days'] > 0:
                print(f"  ⏰ Temporal Analysis: {temporal['predictions_per_day']:.1f} predictions/day")
        
        # Export capabilities
        print("\nTesting export capabilities...")
        
        try:
            # CSV export
            csv_data = self.results_manager.export_to_csv()
            print("  📊 CSV Export: ✅")
            
            # JSON export
            json_data = self.results_manager.export_to_json()
            print("  📋 JSON Export: ✅")
            
            # PDF report (may fail without reportlab)
            try:
                pdf_data = self.results_manager.generate_pdf_report()
                print("  📄 PDF Report: ✅")
            except:
                print("  📄 PDF Report: ⚠️ (requires reportlab)")
                
        except Exception as e:
            print(f"  ❌ Export error: {e}")
    
    def calculate_quality_score(self, quality):
        """Calculate a simple quality score"""
        if quality.total_rows == 0:
            return 0.0
        
        completeness = 1.0 - (quality.missing_values / (quality.total_rows * 2))
        uniqueness = 1.0 - (quality.duplicate_rows / quality.total_rows)
        outlier_ratio = quality.outlier_count / quality.total_rows
        outlier_score = 1.0 - min(outlier_ratio * 2, 1.0)
        size_score = min(quality.total_rows / 1000, 1.0)
        
        return max(0.0, min(1.0, (completeness * 0.3 + uniqueness * 0.2 + outlier_score * 0.3 + size_score * 0.2)))
    
    def quick_demo(self):
        """Run a quick demo for presentations"""
        print("\n⚡ Quick Demo Mode")
        print("-" * 20)
        
        # Load one sample file
        sample_file = "data/kepler_confirmed_planet.csv"
        
        if os.path.exists(sample_file):
            print(f"🔍 Analyzing {os.path.basename(sample_file)}...")
            
            # Load and process
            data, validation = self.data_loader.load_lightcurve(sample_file)
            processed_data = self.data_loader.preprocess_data(data)
            
            # Detect transits
            transits = self.data_loader.detect_transits(processed_data)
            
            print(f"  📊 Data points: {len(data)}")
            print(f"  🔍 Validation: {'✅ Passed' if validation.is_valid else '❌ Failed'}")
            print(f"  🪐 Transits detected: {len(transits)}")
            
            if transits:
                for i, transit in enumerate(transits[:3]):  # Show first 3
                    print(f"    Transit {i+1}: Depth {transit['depth']:.4f}, Duration {transit['duration']:.2f}")
            
            print("  ✅ Analysis complete!")
        else:
            print(f"  ❌ Sample file not found: {sample_file}")

def main():
    """Main demo function"""
    demo = ExoplanetDetectionDemo()
    
    if len(sys.argv) > 1 and sys.argv[1] == "--quick":
        demo.quick_demo()
    else:
        demo.run_complete_demo()

if __name__ == "__main__":
    main()