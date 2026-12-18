# ==================================================
# Script Name : partB_cancel.py
# Owner       : Ganesh Sharma
# Purpose     : Run the cancellation-risk Stage 2 workflow
# Used In     : Project reproduction commands
# ==================================================

import os  # Builds the repository root path.
import sys  # Adds the repository package.

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Finds the project root.
if ROOT_DIR not in sys.path:  # Checks whether the root is available.
    sys.path.insert(0, ROOT_DIR)  # Adds the root for imports.

from src.cancellation_model import run_cancellation_workflow  # Imports the complete workflow.


def main():  # Starts the cancellation workflow.
    run_cancellation_workflow()  # Runs training, selection, test, and saving.


if __name__ == "__main__":  # Runs only when called directly.
    main()  # Calls the workflow entry point.
