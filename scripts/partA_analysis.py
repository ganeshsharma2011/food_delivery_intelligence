# ==================================================
# Script Name : partA_analysis.py
# Owner       : Ganesh Sharma
# Purpose     : Runnable script to execute Part A exploratory data analysis
# Used In     : Part A exploratory analysis execution from repository root
# ==================================================

import os  # Helps locate the repository root folder
import sys  # Lets Python add the project root to import paths

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Finds repository root directory
if ROOT_DIR not in sys.path:  # Checks if repository root is missing from import paths
    sys.path.insert(0, ROOT_DIR)  # Adds repository root so src imports resolve cleanly

from src.data_analysis import main as run_analysis  # Imports main analysis workflow from src/data_analysis.py


def main():  # Runs the Part A exploratory analysis pipeline
    run_analysis()  # Executes loading, merging, Pandas/NumPy checks, skewness, correlations, and report saving


if __name__ == "__main__":  # Runs main only when this script is executed directly
    main()  # Starts Part A exploratory analysis script
