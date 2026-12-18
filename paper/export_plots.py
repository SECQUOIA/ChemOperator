import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "artifacts" / "plots"
TARGET_DIR = ROOT / "paper" / "Figures"
# The formats the plot.py scripts write with --format.
FORMATS = ("png", "pdf", "svg")


def export_plots(source_dir: Path = SOURCE_DIR, target_dir: Path = TARGET_DIR,
                 *, include_seeds: bool = False, formats=("png",)) -> int:
    """Copy result plots in the given formats into the paper's Figures directory.

    Per-seed reconstruction plots under ``seeds/<seed>/`` are skipped unless
    ``include_seeds`` is set; the best seed's plots (lowest final validation
    loss) live beside the aggregated history plot and are always copied.
    """
    copied = 0
    suffixes = {f".{fmt}" for fmt in formats}

    for file_path in sorted(path for path in source_dir.glob("**/*")
                            if path.suffix in suffixes and path.is_file()):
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
    parser.add_argument("--format", nargs="+", choices=FORMATS, default=["png"],
                        help="Plot file formats to copy, e.g. --format pdf (default: png).")
    args = parser.parse_args()
    export_plots(include_seeds=args.include_seeds, formats=args.format)
