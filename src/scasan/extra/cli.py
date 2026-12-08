"""Run an extra experiment by its task name."""
import argparse
import sys

from .tasks import ANALYSIS_GROUPS, ANALYSIS_TASKS, MEASUREMENT_GROUPS, MEASUREMENT_TASKS


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    measurements = (*MEASUREMENT_GROUPS, *MEASUREMENT_TASKS)
    analyses = (*ANALYSIS_GROUPS, *ANALYSIS_TASKS)
    parser = argparse.ArgumentParser(prog="scasan-extra", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=("Measurement tasks\n  " + ", ".join(measurements)
                                             + "\n\nAnalysis tasks\n  " + ", ".join(analyses)
                                             + "\n\nFigures\n  figures"))
    parser.add_argument("task", metavar="TASK", choices=[*measurements, *analyses, "figures"])
    task = parser.parse_args(args[:1]).task
    if task == "figures":
        from .figures import main as draw
        return draw(args[1:])
    if task in measurements:
        from .measurements.cli import main as measure
        return measure(args)
    from .analysis.cli import main as analyze
    return analyze(args)


if __name__ == "__main__":
    main()
