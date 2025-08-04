"""
MeetingMind Backend Setup Script

Automated setup and installation script for MeetingMind backend service.
Handles dependency installation, model downloads, and environment configuration.
"""

import os
import sys
import subprocess
import platform
import logging
from pathlib import Path
from typing import List, Optional
import argparse

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class MeetingMindSetup:
    """Setup manager for MeetingMind backend."""
    
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.project_root = Path(__file__).parent
        self.python_executable = sys.executable
        self.system_info = self._get_system_info()
        
        if verbose:
            logging.getLogger().setLevel(logging.DEBUG)
    
    def _get_system_info(self) -> dict:
        """Get system information."""
        return {
            "platform": platform.system(),
            "architecture": platform.machine(),
            "python_version": platform.python_version(),
            "python_executable": self.python_executable
        }
    
    def _run_command(self, command: List[str], check: bool = True, capture_output: bool = False) -> subprocess.CompletedProcess:
        """Run a system command."""
        logger.debug(f"Running command: {' '.join(command)}")
        
        try:
            result = subprocess.run(
                command,
                check=check,
                capture_output=capture_output,
                text=True,
                cwd=self.project_root
            )
            
            if capture_output and result.stdout:
                logger.debug(f"Command output: {result.stdout}")
            
            return result
            
        except subprocess.CalledProcessError as e:
            logger.error(f"Command failed: {' '.join(command)}")
            logger.error(f"Error: {e}")
            if capture_output and e.stdout:
                logger.error(f"Stdout: {e.stdout}")
            if capture_output and e.stderr:
                logger.error(f"Stderr: {e.stderr}")
            raise
    
    def check_python_version(self) -> bool:
        """Check if Python version is compatible."""
        logger.info("Checking Python version...")
        
        version_info = sys.version_info
        min_version = (3, 8)
        
        if version_info[:2] < min_version:
            logger.error(f"Python {min_version[0]}.{min_version[1]}+ required, found {version_info.major}.{version_info.minor}")
            return False
        
        logger.info(f"Python version {version_info.major}.{version_info.minor}.{version_info.micro} is compatible")
        return True
    
    def check_system_dependencies(self) -> bool:
        """Check for required system dependencies."""
        logger.info("Checking system dependencies...")
        
        required_commands = ["git", "curl"]
        missing_commands = []
        
        for cmd in required_commands:
            try:
                # Use 'where' on Windows instead of 'which'
                if self.system_info["platform"] == "Windows":
                    self._run_command(["where", cmd], capture_output=True)
                else:
                    self._run_command(["which", cmd], capture_output=True)
                logger.debug(f"Found {cmd}")
            except subprocess.CalledProcessError:
                missing_commands.append(cmd)
        
        if missing_commands:
            logger.error(f"Missing system dependencies: {', '.join(missing_commands)}")
            logger.error("Please install missing dependencies and try again")
            return False
        
        logger.info("All system dependencies found")
        return True
    
    def install_python_dependencies(self, upgrade: bool = False) -> bool:
        """Install Python dependencies from requirements.txt."""
        logger.info("Installing Python dependencies...")
        
        requirements_file = self.project_root / "requirements.txt"
        if not requirements_file.exists():
            logger.error("requirements.txt not found")
            return False
        
        try:
            # Upgrade pip first
            logger.info("Upgrading pip...")
            self._run_command([self.python_executable, "-m", "pip", "install", "--upgrade", "pip"])
            
            # Install requirements
            install_cmd = [self.python_executable, "-m", "pip", "install", "-r", str(requirements_file)]
            if upgrade:
                install_cmd.append("--upgrade")
            
            logger.info("Installing packages from requirements.txt...")
            self._run_command(install_cmd)
            
            logger.info("Python dependencies installed successfully")
            return True
            
        except subprocess.CalledProcessError:
            logger.error("Failed to install Python dependencies")
            return False
    
    def download_spacy_model(self) -> bool:
        """Download SpaCy English model."""
        logger.info("Downloading SpaCy English model...")
        
        try:
            # Try to download the model
            self._run_command([
                self.python_executable, "-m", "spacy", "download", "en_core_web_sm"
            ])
            
            logger.info("SpaCy model downloaded successfully")
            return True
            
        except subprocess.CalledProcessError:
            logger.warning("Failed to download SpaCy model via spacy command")
            logger.info("Trying alternative installation method...")
            
            try:
                # Alternative: install via pip
                self._run_command([
                    self.python_executable, "-m", "pip", "install",
                    "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl"
                ])
                
                logger.info("SpaCy model installed via pip")
                return True
                
            except subprocess.CalledProcessError:
                logger.error("Failed to install SpaCy model")
                return False
    
    def setup_directories(self) -> bool:
        """Create necessary directories."""
        logger.info("Setting up directories...")
        
        directories = [
            self.project_root / "uploads",
            self.project_root / "outputs",
            self.project_root / "logs"
        ]
        
        try:
            for directory in directories:
                directory.mkdir(exist_ok=True)
                logger.debug(f"Created directory: {directory}")
            
            # Create .gitkeep files for empty directories
            for directory in directories[:2]:  # uploads and outputs
                gitkeep_file = directory / ".gitkeep"
                if not gitkeep_file.exists():
                    gitkeep_file.touch()
            
            logger.info("Directories set up successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create directories: {e}")
            return False
    
    def test_installation(self) -> bool:
        """Test if installation is working correctly."""
        logger.info("Testing installation...")
        
        try:
            # Test imports
            test_script = '''
import sys
sys.path.append(".")

try:
    from services import TranscriptionService, SummarizationService, ActionExtractionService
    print("[SUCCESS] All services imported successfully")
    
    # Test basic initialization (without loading models)
    print("[SUCCESS] Installation test passed")
    
except ImportError as e:
    print(f"[ERROR] Import error: {e}")
    sys.exit(1)
except Exception as e:
    print(f"[ERROR] Error: {e}")
    sys.exit(1)
'''
            
            result = self._run_command([
                self.python_executable, "-c", test_script
            ], capture_output=True)
            
            if result.stdout:
                print(result.stdout)
            
            logger.info("Installation test passed")
            return True
            
        except subprocess.CalledProcessError as e:
            logger.error("Installation test failed")
            if e.stdout:
                logger.error(f"Output: {e.stdout}")
            if e.stderr:
                logger.error(f"Error: {e.stderr}")
            return False
    
    def create_startup_scripts(self) -> bool:
        """Create startup scripts for easy deployment."""
        logger.info("Creating startup scripts...")
        
        try:
            # Create start_server.py
            start_server_content = '''#!/usr/bin/env python3
"""
MeetingMind Server Startup Script
"""

import uvicorn
from main import app

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )
'''
            
            start_server_file = self.project_root / "start_server.py"
            with open(start_server_file, 'w') as f:
                f.write(start_server_content)
            
            # Make executable on Unix systems
            if self.system_info["platform"] != "Windows":
                os.chmod(start_server_file, 0o755)
            
            # Create shell script for Unix systems
            if self.system_info["platform"] != "Windows":
                start_script_content = f'''#!/bin/bash
# MeetingMind Server Startup Script

cd "{self.project_root}"
{self.python_executable} start_server.py
'''
                
                start_script_file = self.project_root / "start_server.sh"
                with open(start_script_file, 'w') as f:
                    f.write(start_script_content)
                
                os.chmod(start_script_file, 0o755)
            
            # Create batch script for Windows
            else:
                start_script_content = f'''@echo off
REM MeetingMind Server Startup Script

cd /d "{self.project_root}"
"{self.python_executable}" start_server.py
pause
'''
                
                start_script_file = self.project_root / "start_server.bat"
                with open(start_script_file, 'w') as f:
                    f.write(start_script_content)
            
            logger.info("Startup scripts created successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create startup scripts: {e}")
            return False
    
    def create_environment_file(self) -> bool:
        """Create environment configuration file."""
        logger.info("Creating environment configuration...")
        
        try:
            env_content = '''# MeetingMind Backend Environment Configuration

# Server Configuration
HOST=0.0.0.0
PORT=8000
DEBUG=false

# Model Configuration
TRANSCRIPTION_MODEL=base
SUMMARIZATION_MODEL=t5-small

# File Upload Configuration
MAX_FILE_SIZE=104857600  # 100MB
UPLOAD_RETENTION_HOURS=1
OUTPUT_RETENTION_HOURS=24

# Logging Configuration
LOG_LEVEL=INFO
LOG_FILE=logs/meetingmind.log

# Performance Configuration
CHUNK_DURATION=300
MAX_CONCURRENT_TASKS=3
'''
            
            env_file = self.project_root / ".env.example"
            with open(env_file, 'w') as f:
                f.write(env_content)
            
            logger.info("Environment configuration created")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create environment file: {e}")
            return False
    
    def run_full_setup(self, upgrade: bool = False, skip_models: bool = False) -> bool:
        """Run complete setup process."""
        logger.info("Starting MeetingMind Backend setup...")
        logger.info(f"System: {self.system_info['platform']} {self.system_info['architecture']}")
        logger.info(f"Python: {self.system_info['python_version']}")
        
        steps = [
            ("Checking Python version", self.check_python_version),
            ("Checking system dependencies", self.check_system_dependencies),
            ("Installing Python dependencies", lambda: self.install_python_dependencies(upgrade)),
            ("Setting up directories", self.setup_directories),
            ("Creating startup scripts", self.create_startup_scripts),
            ("Creating environment file", self.create_environment_file),
        ]
        
        if not skip_models:
            steps.insert(-2, ("Downloading SpaCy model", self.download_spacy_model))
            steps.append(("Testing installation", self.test_installation))
        
        for step_name, step_func in steps:
            logger.info(f"Step: {step_name}")
            
            if not step_func():
                logger.error(f"Setup failed at step: {step_name}")
                return False
            
            logger.info(f"✅ {step_name} completed")
        
        logger.info("🎉 MeetingMind Backend setup completed successfully!")
        
        # Print next steps
        print("\n" + "="*60)
        print("🚀 SETUP COMPLETE!")
        print("="*60)
        print("\nNext steps:")
        print("1. Start the server:")
        if self.system_info["platform"] != "Windows":
            print(f"   ./start_server.sh")
        else:
            print(f"   start_server.bat")
        print(f"   OR: {self.python_executable} start_server.py")
        print("\n2. Test the API:")
        print("   Open http://localhost:8000/docs in your browser")
        print("\n3. Use the CLI:")
        print(f"   {self.python_executable} cli.py --help")
        print("\n4. Check the documentation:")
        print("   See README.md for detailed usage instructions")
        print("="*60)
        
        return True


def main():
    """Main setup function."""
    parser = argparse.ArgumentParser(description="MeetingMind Backend Setup")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose output")
    parser.add_argument("--upgrade", "-u", action="store_true", help="Upgrade existing packages")
    parser.add_argument("--skip-models", action="store_true", help="Skip model downloads")
    parser.add_argument("--test-only", action="store_true", help="Only run installation test")
    
    args = parser.parse_args()
    
    setup = MeetingMindSetup(verbose=args.verbose)
    
    if args.test_only:
        success = setup.test_installation()
    else:
        success = setup.run_full_setup(upgrade=args.upgrade, skip_models=args.skip_models)
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()

