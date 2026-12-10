# ==================================================  # Marks the start of the required script header.
# Script Name : partB_neural.py  # Names the runnable neural challenger script.
# Owner       : Ganesh Sharma  # Identifies the project owner.
# Purpose     : Run the Commit 9 cancellation neural network  # Summarizes the script's job.
# Used In     : Part B Commit 9 command-line execution  # Shows where the script is used.
# ==================================================  # Marks the end of the required script header.

import os  # Finds the repository root folder.
import sys  # Adds the repository root to Python imports.

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Locates the project folder.
if ROOT_DIR not in sys.path:  # Checks whether the project root is importable.
    sys.path.insert(0, ROOT_DIR)  # Makes src modules available to this runner.

from src.neural_challenger import run_neural_challenger_workflow  # Imports the complete Commit 9 workflow.


def main():  # Starts the neural challenger workflow.
    run_neural_challenger_workflow()  # Runs training, evaluation, checkpoint saving, and reporting.


if __name__ == "__main__":  # Runs only when this script starts directly.
    main()  # Starts the command-line workflow.
