import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "artifacts" / "plots"
TARGET_DIR = ROOT / "paper" / "Figures"


def export_plots(source_dir: Path = SOURCE_DIR, target_dir: Path = TARGET_DIR,
                 *, include_seeds: bool = False) -> int:
    """Copy result plots into the paper's Figures directory.

    Per-seed reconstruction plots under ``seeds/<seed>/`` are skipped unless
    ``include_seeds`` is set; the best seed's plots (lowest final validation
    loss) live beside the aggregated history plot and are always copied.
    """
    copied = 0

    for file_path in sorted(source_dir.glob("**/*.png")):
        relative = file_path.relative_to(source_dir)
        if not include_seeds and "seeds" in relative.parts:
            continue
        destination_path = target_dir / relative

        destination_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file_path, destination_path)
        copied += 1
        print(f"Copied: {file_path} -> {destination_path}")

    return copied


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=export_plots.__doc__)
    parser.add_argument("--include-seeds", action="store_true",
                        help="Also copy per-seed plots under seeds/<seed>/.")
    export_plots(include_seeds=parser.parse_args().include_seeds)
