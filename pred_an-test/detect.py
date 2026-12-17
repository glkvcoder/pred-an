"""Command-line compatibility entry point for the pump analysis notebook."""

import argparse
import json
from pathlib import Path


NOTEBOOK_PATH = Path(__file__).with_name("variant2_analysis.ipynb")


def _load_notebook_library():
    """Load project-owned definition cells without running notebook displays."""
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if "detector-library" in cell["metadata"].get("tags", []):
            source = "".join(cell["source"])
            exec(compile(source, f"{NOTEBOOK_PATH}#{cell['id']}", "exec"), globals())


_load_notebook_library()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("2_\u0432\u0430\u0440\u0438\u0430\u043d\u0442.zip"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    data, points, control, model = run(args.archive, args.output)
    plot_examples(args.output, data, points, control, model)


if __name__ == "__main__":
    main()
