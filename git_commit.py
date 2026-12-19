# ==================================================
# Script Name : git_commit.py
# Purpose     : Commit planned project files on the same Git branch
# ==================================================

import argparse
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent

PROJECT_NAME = "Food Delivery Intelligence Platform"
REPOSITORY_URL = "https://github.com/ganeshsharma2011/food_delivery_intelligence.git"
MAIN_BRANCH = "main"

GIT_EXE = shutil.which("git") or r"C:\Program Files\Git\cmd\git.exe"

COMMIT_SCHEDULE = {
    1: {
        "message": "Part A: Set up project structure and generate initial datasets",
        "files": [
            "data/generate_data.py",
            "data/restaurants.csv",
            "data/customers.csv",
            "data/orders.csv",
            "data/anomaly_truth.csv",
            "data/interactions.csv",
            "data/tickets.csv",
            "data/help_center.json",
            "data/golden_set.json",
            "README.md",
            "requirements.txt",
        ],
    },
    2: {
        "message": "Part A: Implement food order data cleaning module",
        "files": ["src/cleaning.py"],
    },
    3: {
        "message": "Part A: Add data validation and train test split",
        "files": [
            "src/data_audit.py",
            "scripts/partA_data_audit.py",
            "data/train.csv",
            "data/test.csv",
            "data/train_imputed.csv",
            "data/test_imputed.csv",
        ],
    },
    4: {
        "message": "Part A: Add exploratory data analysis and audit report",
        "files": ["src/data_analysis.py", "scripts/partA_analysis.py", "reports/partA_data_audit.md"],
    },
    5: {
        "message": "Part A: Perform statistical hypothesis tests on training data",
        "files": [
            "src/hypothesis_testing.py",
            "scripts/partA_hypothesis_testing.py",
            "reports/partA_data_audit.md",
        ],
    },
    6: {
        "message": "Part B: Build feature engineering and preprocessing pipeline",
        "files": ["src/feature_engineering.py", "src/model_preprocessing.py"],
    },
    7: {
        "message": "Part B: Train and evaluate delivery time ETA model",
        "files": [
            "src/eta_model.py",
            "scripts/partB_eta.py",
            "reports/partB_eta_model.md",
            "experiments/experiment_log.csv",
            "models/eta_pipeline.joblib",
        ],
    },
    8: {
        "message": "Part B: Train and evaluate cancellation risk classifier",
        "files": [
            "src/cancellation_model.py",
            "scripts/partB_cancel.py",
            "models/cancel_pipeline.joblib",
            "models/cancel_threshold.json",
            "reports/partB_cancel_risk.md",
        ],
    },
    9: {
        "message": "Part B: Build neural challenger model and compare results",
        "files": [
            "src/neural_challenger.py",
            "scripts/partB_neural.py",
            "models/cancel_mlp.pt",
            "reports/partB_neural_challenger.md",
        ],
    },
    10: {
        "message": "Part C: Add segmentation anomaly detection and recommender",
        "files": [
            "src/customer_segmentation.py",
            "src/anomaly_detection.py",
            "src/restaurant_recommender.py",
            "scripts/partC_customer_intelligence.py",
            "reports/partC_customer_intelligence.md"

        ],
    },
    11: {
        "message": "Part D: Build support assistant with RAG and guardrails",  # Names the complete Part D deliverable.
        "files": [
            "app/__init__.py",  # Includes the reusable app package.
            "app/local_model.py",  # Includes local model loading and explicit fallbacks.
            "app/ticket_triage.py",  # Includes prompt-based ticket evaluation.
            "app/retrieval.py",  # Includes dense, BM25, hybrid, and reranked search.
            "app/support_assistant.py",  # Includes the callable policy assistant.
            "app/rag_evaluation.py",  # Includes retrieval, threshold, and answer evaluation.
            "app/support_config.json",  # Includes the measured reusable runtime settings.
            "guardrails/__init__.py",  # Includes the reusable guardrails package.
            "guardrails/input_guard.py",  # Includes input safety checks.
            "guardrails/output_guard.py",  # Includes output privacy filters.
            "prompts/triage_zero_shot.txt",  # Includes the zero-shot classifier prompt.
            "prompts/triage_few_shot.txt",  # Includes the few-shot classifier prompt.
            "prompts/rag_answer.txt",  # Includes the grounded answer prompt.
            "prompts/judge_rubric.txt",  # Includes the evaluation rubric.
            "scripts/partD_build_index.py",  # Includes the reproducible local index builder.
            "scripts/partD_support_assistant.py",  # Includes the complete evaluation runner.
            "data/oos_questions.json",  # Includes the eight reviewed OOS questions.
            "data/partD_human_scores.csv",  # Includes the human evaluation entry sheet.
            "reports/partD_support_assistant.md",  # Includes the measured Part D report.
            "requirements.txt",  # Includes declared project dependencies.
            ".gitignore",  # Excludes generated local stores and caches.
            "README.md",  # Includes reproduction instructions.
        ],
    },
    12: {
        "message": "Part E: Add API serving MLOps and responsible AI",
        "files": [
            "app/dashboard_data.py",
            "app/main.py",
            "app/schemas.py",
            "app/static/dashboard.css",
            "app/static/dashboard.html",
            "app/static/dashboard.js",
            "docs/decisions.md",
            "docs/model_card_cancel_risk.md",
            "docs/model_card_eta.md",
            "docs/verification_log.md",
            "mlops/artifacts.py",
            "mlops/drift.py",
            "mlops/monitoring.py",
            "mlops/part_e_report.py",
            "mlops/pipeline_gates.py",
            "mlops/responsible_ai.py",
            "tests/__init__.py",
            "tests/api_checks.py",
            "tests/dashboard_checks.py",
            "tests/monitoring_simulation.py",
            ".gitattributes",
            ".dockerignore",
            "Dockerfile",
            "scripts/partE_serving_and_responsible_ai.py",
            "reports/partE_serving_and_responsible_ai.md",
            "src/__init__.py",
            "src/features.py",
            "README.md",
        ],
    },
}


def run_git_command(args, *, raw=False):
    try:
        result = subprocess.run(
            [GIT_EXE] + args,
            cwd=ROOT,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            text=True,
            check=False,
        )
        if raw and result.returncode == 0:
            return True, result.stdout
        return result.returncode == 0, (
            result.stdout + result.stderr
        ).strip()
    except FileNotFoundError:
        return False, "Git is not installed or not in PATH."


def check_git_installed():
    ok, output = run_git_command(["--version"])
    if not ok:
        print("Error:", output)
    return ok


def ensure_main_repo():
    if (ROOT / ".git").exists():
        return True

    ok, output = run_git_command(["init", "-b", MAIN_BRANCH])
    print(output if ok else f"Could not start Git repo: {output}")
    return ok


def configure_github_repository():
    """Set this project to the correct GitHub remote and main branch."""
    print(f"\\nProject: {PROJECT_NAME}")

    if not os.path.isfile(GIT_EXE) and not shutil.which("git"):
        print("Git was not found. Install Git or add it to your PATH.")
        return False

    if not ensure_main_repo():
        return False

    ok, branch = run_git_command(["branch", "--show-current"])
    if not ok:
        print("Could not identify the current Git branch:", branch)
        return False

    if branch != MAIN_BRANCH:
        main_exists, _ = run_git_command([
            "show-ref", "--verify", "--quiet", f"refs/heads/{MAIN_BRANCH}"
        ])
        if main_exists:
            ok, output = run_git_command(["switch", MAIN_BRANCH])
        else:
            ok, output = run_git_command(["branch", "-M", MAIN_BRANCH])

        if not ok:
            print("Could not switch to main:", output)
            return False
        print("Set the current branch to main.")

    _, remotes = run_git_command(["remote"])
    if "origin" in remotes.splitlines():
        current_url_ok, current_url = run_git_command(["remote", "get-url", "origin"])
        if not current_url_ok:
            print("Could not read the origin remote:", current_url)
            return False
        if current_url.rstrip("/") != REPOSITORY_URL.rstrip("/"):
            ok, output = run_git_command(["remote", "set-url", "origin", REPOSITORY_URL])
            if not ok:
                print("Could not update origin:", output)
                return False
            print("Updated origin to the Food Delivery Intelligence repository.")
        else:
            print("GitHub repository is already configured.")
    else:
        ok, output = run_git_command(["remote", "add", "origin", REPOSITORY_URL])
        if not ok:
            print("Could not add origin:", output)
            return False
        print("Added the GitHub repository as origin.")

    print(f"Repository: {REPOSITORY_URL}")
    print(f"Branch: {MAIN_BRANCH}")
    return True


def check_same_branch():
    ok, branch = run_git_command(["branch", "--show-current"])
    if not ok or branch != MAIN_BRANCH:
        print(f"Please use the {MAIN_BRANCH} branch before committing.")
        return False
    print(f"Current branch: {branch}")
    return True



def show_schedule():
    print("\nPlanned Git Commits:")
    for number, info in COMMIT_SCHEDULE.items():
        print(f"  {number}. {info['message']}")


def inspect_files(paths):
    # Keep both status columns, including the leading space for unstaged edits.
    ok, output = run_git_command([
        "--no-optional-locks", "status", "--porcelain=v1", "-z",
        "--no-renames", "--untracked-files=all", "--ignored", "--", *paths,
    ], raw=True)
    if not ok:
        raise RuntimeError(output)
    changes = {entry[3:]: entry[:2] for entry in output.split("\0") if entry}
    states = {}
    for path in paths:
        code = changes.get(path)
        if not (ROOT / path).is_file():
            state = "Missing"
        elif code is None:
            state = "Already committed"
        elif code == "??":
            state = "Untracked"
        elif code == "!!":
            state = "Ignored"
        elif "U" in code or code in ("AA", "DD"):
            state = "Conflict"
        elif code.startswith("A"):
            state = "Staged addition"
        else:
            state = "Modified"
        states[path] = state
    return states


def show_files(paths):
    states = inspect_files(paths)
    found = len(paths) - list(states.values()).count("Missing")
    print(f"Found {found} of {len(paths)} planned files.")
    for path, state in states.items():
        print(f"  {state}: {path}")
    return states


def audit_schedule():
    complete = True
    for number, info in COMMIT_SCHEDULE.items():
        print(f"\n{number}. {info['message']}")
        states = show_files(info["files"])
        if any(state in ("Missing", "Ignored", "Conflict") for state in states.values()):
            complete = False
    return complete


def ask_commit_choice():
    raw = input("\nEnter commit number (1-12): ").strip()

    if raw.isdigit() and int(raw) in COMMIT_SCHEDULE:
        return int(raw)

    print("Invalid choice. Please enter a number from 1 to 12.")
    return None


def ask_commit_message(default_message):
    print(f"Default message: {default_message}")
    custom = input("Press Enter to keep it, or type a new message: ").strip()
    return custom if custom else default_message


def stage_files(files):
    ok, output = run_git_command(["add", "--"] + files)

    if not ok:
        print("Failed to stage files:", output)
    return ok


def commit_changes(message, files):
    ok, output = run_git_command(["commit", "--only", "-m", message, "--", *files])
    print(output)
    return ok


def show_commit_result():
    _, branch = run_git_command(["branch", "--show-current"])
    _, status = run_git_command(["status", "-s"])
    _, latest = run_git_command(["log", "-1", "--oneline"])

    print(f"\nBranch: {branch}")
    print("Latest commit:", latest if latest else "None yet")
    print("Remaining changes:\n" + (status if status else "Working tree clean"))


def execute_commit_step(info):
    states = show_files(info["files"])
    if any(state in ("Missing", "Ignored", "Conflict") for state in states.values()):
        print("Resolve the listed issues before staging this step.")
        return
    files = [path for path, state in states.items() if state != "Already committed"]
    if not files:
        print("Nothing to commit.")
        return

    if not stage_files(files):
        return

    ok, staged = run_git_command(["diff", "--cached", "--name-only", "--", *files])
    if not ok:
        print("Could not inspect staged files:", staged)
        return
    if not staged:
        print("No new changes were staged. Nothing to commit.")
        return

    print("\nFiles staged for this commit:")
    print(staged)

    confirm = input("\nCreate this commit on main? (y/n): ").strip().lower()
    if confirm != "y":
        print("Commit cancelled. Your files have not been committed.")
        return

    message = ask_commit_message(info["message"])

    if commit_changes(message, files):
        show_commit_result()
        print("\nYour commit is saved locally on main.")
        print("To upload it to GitHub, run: git push origin main")


def main():
    parser = argparse.ArgumentParser(description=PROJECT_NAME)
    parser.add_argument("--audit", action="store_true", help="Check all steps without changing Git")
    if parser.parse_args().audit:
        return 0 if audit_schedule() else 1

    if not check_git_installed():
        return

    if not configure_github_repository():
        return

    if not check_same_branch():
        return

    show_schedule()
    choice = ask_commit_choice()

    if choice is not None:
        execute_commit_step(COMMIT_SCHEDULE[choice])


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as error:
        raise SystemExit(f"Git inspection failed: {error}") from error
