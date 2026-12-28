# This file is used to configure pytest for the project. It ensures that the project's root directory is added to the Python import path, allowing tests to import modules from the main application code without issues.
import sys
from pathlib import Path

# Add project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
