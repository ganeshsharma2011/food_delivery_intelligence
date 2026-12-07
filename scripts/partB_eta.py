# ==================================================  # Marks the start of the required script header
# Script Name : partB_eta.py  # Names the runnable ETA workflow
# Owner       : Ganesh Sharma  # Identifies the project owner
# Purpose     : Run the Commit 7 ETA modelling workflow  # Summarizes the script's job
# Used In     : Part B Commit 7 command-line execution  # Shows where the script is used
# ==================================================  # Marks the end of the required script header

import os  # Helps locate the repository root folder
import sys  # Lets Python add the project root to imports

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Finds the repository root
if ROOT_DIR not in sys.path:  # Checks whether the root is already importable
    sys.path.insert(0, ROOT_DIR)  # Adds the root so src imports work

from src.eta_model import run_eta_modelling  # Imports the shared ETA workflow


def main():  # Runs the Commit 7 modelling workflow
    run_eta_modelling()  # Starts model comparison, final evaluation, and report writing


if __name__ == "__main__":  # Runs only when this file is started directly
    main()  # Starts the command-line workflow
