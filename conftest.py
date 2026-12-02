# Lets `python -m pytest` run from the repository root: the test modules import
# their siblings flatly (`import estimators`), so put fedhetx/ on sys.path.
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fedhetx"))
