"""Restore the original code layout in a new directory for a raw-data replay."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New directory for a replay project.")
    args = parser.parse_args()
    dest = args.destination.resolve()
    if dest.exists():
        parser.error(f"Choose a new directory. This path already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    package = Path(__file__).resolve().parent
    with TemporaryDirectory(dir=dest.parent) as work:
        project = Path(work) / "project"
        project.mkdir()
        for dataset in ("Set7", "Set8"):
            source = package / dataset
            home = project if dataset == "Set7" else project / dataset
            for group in sorted(source.iterdir()):
                if not (group / "code").is_dir():
                    continue
                if group.name.startswith("Step"):
                    stage = "Stage" + str(int(group.name[4:6]))
                else:
                    stage = "Summary"
                shutil.copytree(group / "code", home / f"{dataset}_{stage}" / "code")
            if dataset == "Set8":
                for name in ("run_set8.py", "compare_sets.py"):
                    shutil.copy2(source / name, home / name)
        project.rename(dest)
    print(f"Code ready in {dest}. Place the supplied raw_data directory there before running Step 1.")


if __name__ == "__main__":
    main()

