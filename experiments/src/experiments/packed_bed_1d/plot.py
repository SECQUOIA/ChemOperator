"""Plot canonical packed-bed direct/POD DeepONet runs."""

from __future__ import annotations

import argparse

from chem_operator.plotting import (
    add_plot_run_arguments,
    plot_selected_runs,
    print_plot_paths,
    select_plot_runs,
    use_publication_style,
)
from experiments.paths import example_paths

PATHS = example_paths(__file__)
PROBLEM_ID = "packed_bed_1d"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_plot_run_arguments(parser, root=PATHS.root, problem_id=PROBLEM_ID,
                           cases=3)
    args = parser.parse_args()
    use_publication_style(use_tex=args.use_tex, formats=args.format)
    runs = select_plot_runs(args, parser, problem_id=PROBLEM_ID)
    paths = plot_selected_runs(runs, args.output_dir, cases=args.cases)
    print_plot_paths(paths)


if __name__ == "__main__":
    main()
