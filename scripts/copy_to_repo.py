"""
Stage everything that should go into the CAO-Algorithm Git repo.

What it copies into CAO-Algorithm/:
  - Round1/                      ← all CSVs + MD reports (skip PNGs)
  - experiments/                 ← only results.csv + convergence.csv per func
                                   (skip raw_runs.csv — 623 MB and redundant)
  - competitors/{jso,lshade,laoa,fgo,octopus,schrodinger}_algo/  (.py only)
  - cao_studies/{cao_ablation,cao_param_sweep,xpl_xpt,constraint_handling}/
  - scripts/run_*.py + scripts/round1_*.py
  - .gitignore  (covers __pycache__ + raw_runs.csv just in case)

Skipped: PNG figures, Excel workbooks, __pycache__, raw_runs.csv.
"""

import os
import shutil

HERE     = os.path.dirname(os.path.abspath(__file__))
DST_REPO = os.path.join(HERE, "CAO-Algorithm")

INCLUDE_EXPERIMENT_FILES = {"results.csv", "convergence.csv"}
EXCLUDE_EXPERIMENT_FILES = {"raw_runs.csv"}
EXCLUDE_DIRS  = {"__pycache__", ".git", ".venv", "Convergence Plots",
                 "Box Plots", "Excel Files"}
EXCLUDE_EXTS  = {".png", ".jpg", ".jpeg", ".xlsx", ".pyc"}

ALGO_MODULES = ["jso_algo", "lshade_algo", "laoa_algo",
                "fgo_algo", "octopus_algo", "schrodinger_algo"]
STUDY_MODULES = ["cao_ablation", "cao_param_sweep",
                 "xpl_xpt", "constraint_handling"]

n_copied = 0


def _ok_dir(name):
    return name not in EXCLUDE_DIRS


def _ok_file(name, allow_csv_filter=False):
    if name.startswith("."):
        return False
    ext = os.path.splitext(name)[1].lower()
    if ext in EXCLUDE_EXTS:
        return False
    if allow_csv_filter and ext == ".csv" and name in EXCLUDE_EXPERIMENT_FILES:
        return False
    return True


def copy_tree(src, dst, only_csv_results=False):
    global n_copied
    if not os.path.isdir(src):
        return
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if _ok_dir(d)]
        rel = os.path.relpath(root, src)
        target_dir = dst if rel == "." else os.path.join(dst, rel)
        os.makedirs(target_dir, exist_ok=True)
        for fname in files:
            if not _ok_file(fname, allow_csv_filter=only_csv_results):
                continue
            if only_csv_results:
                ext = os.path.splitext(fname)[1].lower()
                # In experiments tree only keep results.csv + convergence.csv
                if ext == ".csv" and fname not in INCLUDE_EXPERIMENT_FILES:
                    continue
                if ext != ".csv":
                    continue
            src_file = os.path.join(root, fname)
            dst_file = os.path.join(target_dir, fname)
            shutil.copy2(src_file, dst_file)
            n_copied += 1


def copy_python_files(src, dst):
    """Copy .py files from a flat list (no recursion needed for module dirs)."""
    global n_copied
    if not os.path.isdir(src):
        return
    os.makedirs(dst, exist_ok=True)
    for fname in os.listdir(src):
        if fname.endswith(".py"):
            shutil.copy2(os.path.join(src, fname), os.path.join(dst, fname))
            n_copied += 1


def copy_scripts():
    global n_copied
    dst = os.path.join(DST_REPO, "scripts")
    os.makedirs(dst, exist_ok=True)
    for fname in os.listdir(HERE):
        if not fname.endswith(".py"):
            continue
        if fname.startswith("run_") or fname.startswith("round1_") \
                or fname == "truncate_cec2022_to_500.py" \
                or fname == "fix_ga_f8.py" \
                or fname == "copy_to_repo.py":
            shutil.copy2(os.path.join(HERE, fname), os.path.join(dst, fname))
            n_copied += 1


def write_gitignore():
    path = os.path.join(DST_REPO, ".gitignore")
    content = """# Python
__pycache__/
*.pyc
*.pyo

# Virtual envs
.venv/
venv/

# Raw 30-run CSVs (too large for git — kept locally only)
**/raw_runs.csv

# Local IDE
.vscode/
.idea/

# Stray plots / reports we don't want pushed
*.png
*.jpg
*.jpeg
*.xlsx
"""
    with open(path, "w") as f:
        f.write(content)


def main():
    print(f"Source : {HERE}")
    print(f"Target : {DST_REPO}\n")

    # 1. Round1 — CSVs + MD reports (PNGs already excluded by extension)
    print("Copying Round1/ ...")
    copy_tree(os.path.join(HERE, "Round1"),
              os.path.join(DST_REPO, "Round1"))

    # 2. experiments — only results.csv + convergence.csv per function folder
    print("Copying experiments/ (small CSVs only)...")
    copy_tree(os.path.join(HERE, "experiments"),
              os.path.join(DST_REPO, "experiments"),
              only_csv_results=True)

    # 3. competitor algorithm modules
    print("Copying competitor algorithms...")
    for m in ALGO_MODULES:
        copy_python_files(os.path.join(HERE, m),
                          os.path.join(DST_REPO, "competitors", m))

    # 4. CAO study modules
    print("Copying CAO study modules...")
    for m in STUDY_MODULES:
        copy_python_files(os.path.join(HERE, m),
                          os.path.join(DST_REPO, "cao_studies", m))

    # 5. runner + aggregation scripts
    print("Copying scripts...")
    copy_scripts()

    # 6. .gitignore
    print("Writing .gitignore...")
    write_gitignore()

    print(f"\nDone. {n_copied} files copied into CAO-Algorithm/.")


if __name__ == "__main__":
    main()
