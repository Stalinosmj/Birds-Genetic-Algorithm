#!/usr/bin/env python3
"""
Setup script for Learning to Fly Evolution Simulation
"""

import os
import sys
import subprocess
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        print(f"Current version: {sys.version}")
        return False
    print(f"✅ Python version: {sys.version.split()[0]}")
    return True

def install_requirements():
    """Install required packages"""
    print("📦 Installing required packages...")

    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ All packages installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install packages: {e}")
        return False

def create_directories():
    """Create necessary directories"""
    directories = ["saves", "stats", "logs", "analysis_results"]

    print("📁 Creating directories...")
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"  ✅ {directory}/")

    return True

def run_tests():
    """Run basic tests to verify installation"""
    print("🧪 Running tests...")

    try:
        # Change to tests directory
        test_path = Path("tests") / "test_basic.py"
        if test_path.exists():
            result = subprocess.run([sys.executable, str(test_path)], 
                                  capture_output=True, text=True)

            if result.returncode == 0:
                print("✅ All tests passed")
                return True
            else:
                print("❌ Some tests failed")
                print(result.stdout)
                print(result.stderr)
                return False
        else:
            print("⚠️  Test file not found, skipping tests")
            return True

    except Exception as e:
        print(f"❌ Error running tests: {e}")
        return False

def main():
    """Main setup function"""
    print("🐦 Learning to Fly - Setup Script")
    print("=" * 50)

    # Check Python version
    if not check_python_version():
        sys.exit(1)

    # Install requirements
    if not install_requirements():
        print("\n❌ Setup failed during package installation")
        sys.exit(1)

    # Create directories
    if not create_directories():
        print("\n❌ Setup failed during directory creation")
        sys.exit(1)

    # Run tests
    if not run_tests():
        print("\n⚠️  Setup completed but tests failed")
        print("The simulation might still work, try running:")
        print("python main.py")
    else:
        print("\n🎉 Setup completed successfully!")
        print("\nTo start the simulation:")
        print("  python main.py")
        print("\nFor help:")
        print("  python main.py --help")
        print("\nFor examples:")
        print("  python examples/usage_examples.py")

if __name__ == "__main__":
    main()
