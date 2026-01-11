#!/usr/bin/env python3
"""
Integrated ML Platform - Startup Script
Run this script to start the integrated platform
"""

import os
import sys
import subprocess

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 7):
        print("Error: Python 3.7 or higher is required")
        sys.exit(1)
    print(f"Python {sys.version.split()[0]} detected")

def check_dependencies():
    """Check if required dependencies are installed"""
    required_packages = [
        'flask', 'numpy', 'pandas', 'scikit-learn', 
        'tensorflow', 'pillow', 'opencv-python', 'xgboost'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"{package} is installed")
        except ImportError:
            missing_packages.append(package)
            print(f"{package} is missing")
    
    if missing_packages:
        print(f"\nMissing packages: {', '.join(missing_packages)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    return True

def create_directories():
    """Create necessary directories"""
    directories = ['uploads', 'models', 'static']
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"Created {directory} directory")
        else:
            print(f"{directory} directory exists")

def setup_environment():
    """Set up the environment"""
    print("Setting up Integrated ML Platform...")
    print("=" * 50)
    
    check_python_version()
    
    if not check_dependencies():
        print("\nPlease install missing dependencies first.")
        return False
    
    create_directories()
    
    print("\nEnvironment setup complete!")
    return True

def main():
    """Main function to run the platform"""
    print("Integrated ML Platform")
    print("Combining Fire Detection, Illegal Mining Detection, and Plant Disease Detection")
    print("=" * 80)
    
    # Setup environment
    if not setup_environment():
        return
    
    print("\nStarting Flask application...")
    print("Access the platform at: http://localhost:5000")
    print("Press Ctrl+C to stop the server")
    print("=" * 80)
    
    try:
        # Import and run the Flask app
        from app import app
        app.run(debug=True, host='0.0.0.0', port=5000)
    except KeyboardInterrupt:
        print("\nShutting down the platform...")
    except Exception as e:
        print(f"\nError starting the application: {e}")
        print("Please check the error message above and try again.")

if __name__ == "__main__":
    main()
