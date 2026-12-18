# ==================================================
# Script Name : partA_hypothesis_testing.py
# Owner       : Ganesh Sharma
# Purpose     : Runnable script to execute Part A hypothesis tests and CI
# Used In     : Part A Commit 5 statistical hypothesis testing execution
# ==================================================

import os  # Helps locate the repository root directory
import sys  # Lets Python add the project root to import paths

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Finds repository root directory
if ROOT_DIR not in sys.path:  # Checks if repository root is missing from import paths
    sys.path.insert(0, ROOT_DIR)  # Adds repository root so src imports resolve cleanly

from src.hypothesis_testing import main as run_hypothesis_tests  # Imports main testing workflow from src/hypothesis_testing.py


def main():  # Runs the Part A hypothesis testing workflow
    run_hypothesis_tests()  # Executes all statistical tests and appends results to reports/partA_data_audit.md


if __name__ == "__main__":  # Runs main only when this script is executed directly
    main()  # Starts Part A hypothesis testing script
