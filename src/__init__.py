"""Makes ``src`` importable when the package is run from outside the repository folder.

Example, from the folder that contains the repository:
    python -m Open-ECG-Digitizer.src.digitize --config inference_wrapper.yml
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
