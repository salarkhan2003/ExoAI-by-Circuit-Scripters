"""
Error handling and recovery utilities
"""

import streamlit as st
import traceback
import logging
from typing import Any, Callable, Optional
from functools import wraps

class ErrorHandler:
    """Handle errors gracefully in the Streamlit app"""
    
    @staticmethod
    def safe_execute(func: Callable, *args, error_message: str = "An error occurred", **kwargs) -> Any:
        """
        Safely execute a function with error handling
        
        Args:
            func: Function to execute
            *args: Function arguments
            error_message: Custom error message
            **kwargs: Function keyword arguments
            
        Returns:
            Function result or None if error occurred
        """
        try:
            return func(*args, **kwargs)
        except Exception as e:
            st.error(f"❌ {error_message}: {str(e)}")
            
            # Show detailed error in expander for debugging
            with st.expander("🔍 Error Details (for debugging)", expanded=False):
                st.code(traceback.format_exc())
            
            return None
    
    @staticmethod
    def handle_data_error(error: Exception, context: str = "data processing") -> None:
        """Handle data-related errors with helpful suggestions"""
        error_msg = str(error).lower()
        
        if "no columns to parse" in error_msg or "empty" in error_msg:
            st.error("❌ The uploaded file appears to be empty or has no readable data.")
            st.info("💡 **Suggestions:**")
            st.write("- Check that your file contains data")
            st.write("- Ensure the file is not corrupted")
            st.write("- Try a different file format (CSV, Excel, etc.)")
            
        elif "could not convert" in error_msg or "invalid literal" in error_msg:
            st.error("❌ Some data values could not be converted to numbers.")
            st.info("💡 **Suggestions:**")
            st.write("- Check for non-numeric values in time/flux columns")
            st.write("- Remove or replace text values with numbers")
            st.write("- Ensure decimal points use '.' not ','")
            
        elif "time" in error_msg or "flux" in error_msg:
            st.error("❌ Required columns (time, flux) not found or invalid.")
            st.info("💡 **Suggestions:**")
            st.write("- Rename your time column to 'time' or similar")
            st.write("- Rename your brightness column to 'flux' or similar")
            st.write("- Ensure both columns contain numeric data")
            
        else:
            st.error(f"❌ Error during {context}: {str(error)}")
            st.info("💡 **General Suggestions:**")
            st.write("- Check your file format and content")
            st.write("- Try using one of the sample datasets first")
            st.write("- Ensure your data follows the expected format")
    
    @staticmethod
    def handle_model_error(error: Exception, context: str = "model operation") -> None:
        """Handle model-related errors"""
        error_msg = str(error).lower()
        
        if "not trained" in error_msg or "no model" in error_msg:
            st.error("❌ No trained model available.")
            st.info("💡 **Solution:** Go to the 'Train Model' page and train a model first.")
            
        elif "feature" in error_msg or "shape" in error_msg:
            st.error("❌ Data format doesn't match the trained model.")
            st.info("💡 **Suggestions:**")
            st.write("- Ensure your test data has the same format as training data")
            st.write("- Retrain the model with your current data format")
            
        elif "memory" in error_msg or "out of memory" in error_msg:
            st.error("❌ Not enough memory for this operation.")
            st.info("💡 **Suggestions:**")
            st.write("- Try with a smaller dataset")
            st.write("- Reduce model complexity")
            st.write("- Close other applications to free memory")
            
        else:
            st.error(f"❌ Model error during {context}: {str(error)}")
    
    @staticmethod
    def handle_api_error(error: Exception, context: str = "API call") -> None:
        """Handle API-related errors"""
        error_msg = str(error).lower()
        
        if "api key" in error_msg or "authentication" in error_msg:
            st.error("❌ API authentication failed.")
            st.info("💡 **Solution:** Check your API key configuration.")
            
        elif "rate limit" in error_msg or "quota" in error_msg:
            st.error("❌ API rate limit exceeded.")
            st.info("💡 **Solution:** Wait a moment and try again, or use a local model.")
            
        elif "network" in error_msg or "connection" in error_msg:
            st.error("❌ Network connection error.")
            st.info("💡 **Solution:** Check your internet connection and try again.")
            
        else:
            st.error(f"❌ API error during {context}: {str(error)}")

def safe_streamlit_function(error_message: str = "An error occurred"):
    """Decorator for safe execution of Streamlit functions"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                ErrorHandler.handle_data_error(e, func.__name__)
                return None
        return wrapper
    return decorator