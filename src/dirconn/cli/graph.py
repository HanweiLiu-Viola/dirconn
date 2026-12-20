"""The ``dirconn-graph`` command: read a connectivity matrix, test it, write a derivatives result.

The command runs :func:`dirconn.io.connectome.read_connectome`,
:func:`dirconn.graph.node_metrics_by_density`, :func:`dirconn.graph.graph_test` and
:func:`dirconn.io.graph_derivatives.write_graph_result`, in this order. Each stage catches only
its expected exceptions (rule G3-7 in ``docs/decisions/0008-graph-analysis.md``); any other
exception is an error in the program and shows its traceback.

Exit codes: 0 the result is written; 1 an input, metric, null-model or file error, or the result
exists without ``--overwrite``; 2 invalid arguments (argparse).
"""

from __future__ import annotations

import argparse
import inspect
import re
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import dirconn
from dirconn.data.exceptions import DirconnWarning
from dirconn.graph import (
    GraphInputError,
    GraphMetricError,
    NullModelError,
    graph_test,
    node_metrics_by_density,
)
from dirconn.graph.metrics import LENGTHS, NORMALIZE
from dirconn.graph.testing import ALTERNATIVES
from dirconn.io.connectome import read_connectome
from dirconn.io.derivatives import derivative_root
from dirconn.io.graph_derivatives import BIDS_DATATYPES, graph_result_files, write_graph_result
from dirconn.stats.correction import METHODS

__all__ = ["DEFAULT_NODE_METRICS", "PROG", "build_parser", "main"]

PROG = "dirconn-graph"
DEFAULT_NODE_METRICS: tuple[str, ...] = ("degree", "clustering")
"""Node-level metrics of the command when ``--node-metrics`` is not given."""

EXIT_OK, EXIT_FAILED = 0, 1
_LABEL = re.compile(r"^[A-Za-z0-9]+$")


def _defaults(function: Any) -> dict[str, Any]:
    return {
        name: p.default
        for name, p in inspect.signature(function).parameters.items()
        if p.default is not inspect.Parameter.empty
    }


READ_DEFAULTS = _defaults(read_connectome)
TEST_DEFAULTS = _defaults(graph_test)


# ---------------------------------------------------------------------- argument types


def _label(prefix: str) -> Any:
    def convert(text: str) -> str:
        value = text[len(prefix) :] if text.startswith(prefix) else text
        if not _LABEL.match(value):
            raise argparse.ArgumentTypeError(
                f"expected letters and digits only (with or without {prefix!r}), got {text!r}"
            )
        return value

    return convert


def _desc(text: str) -> str:
    if not _LABEL.match(text):
        raise argparse.ArgumentTypeError(f"expected letters and digits only, got {text!r}")
    return text


def _integer(minimum: int) -> Any:
    def convert(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
        if value < minimum:
            raise argparse.ArgumentTypeError(
                f"expected an integer of {minimum} or more, got {value}"
            )
        return value

    return convert


def _probability(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from None
    if not 0 < value < 1:
        raise argparse.ArgumentTypeError(f"expected a number in (0, 1), got {value}")
    return value


def _density(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from None
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError(f"expected a density in (0, 1], got {value}")
    return value


def _header(text: str) -> bool | str:
    values: dict[str, bool | str] = {"auto": "auto", "yes": True, "no": False}
    if text not in values:
        raise argparse.ArgumentTypeError(f"expected auto, yes or no, got {text!r}")
    return values[text]


def _delimiter(text: str) -> str:
    value = {"tab": "\t", "\\t": "\t", "space": " "}.get(text, text)
    if len(value) != 1:
        raise argparse.ArgumentTypeError(f"expected one character, 'tab' or 'space', got {text!r}")
    return value


# ---------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    """Return the parser of the ``dirconn-graph`` command.

    Returns
    -------
    argparse.ArgumentParser
        The positional ``matrix`` and the options of ``read_connectome``, ``graph_test``,
        the node-level metrics and the output. A default is the default of the function.
    """
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Graph analysis of one connectivity matrix: test graph-level metrics against a "
            "degree-preserving null model over a density grid, compute node-level metrics, and "
            "write the result as a BIDS derivatives result."
        ),
        epilog=(
            "Exit codes: 0 the result is written; 1 an input, metric, null-model or file error, "
            "or the result exists without --overwrite; 2 invalid arguments."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {dirconn.__version__}")
    parser.add_argument("matrix", type=Path, help="Text file with one matrix row on each line.")

    read = parser.add_argument_group("reading (read_connectome)")
    read.add_argument(
        "--kind",
        choices=("structural", "functional"),
        default=READ_DEFAULTS["kind"],
        help="Kind of connectivity (default: %(default)s).",
    )
    read.add_argument(
        "--directed",
        action="store_true",
        default=READ_DEFAULTS["directed"],
        help="The matrix describes a directed graph (row = source, column = target).",
    )
    read.add_argument(
        "--triangle",
        choices=("full", "upper", "lower"),
        default=READ_DEFAULTS["triangle"],
        help="Part of an undirected matrix that the file stores (default: full matrix).",
    )
    sources = read.add_mutually_exclusive_group()
    sources.add_argument("--labels", type=Path, help="Tab-separated node table with 'name'.")
    sources.add_argument("--lut", type=Path, help="MRtrix3 or FreeSurfer lookup table.")
    read.add_argument(
        "--coord-units",
        choices=("m", "mm"),
        default=READ_DEFAULTS["coord_units"],
        help="Units of the x, y, z columns of --labels.",
    )
    read.add_argument(
        "--header",
        type=_header,
        default=READ_DEFAULTS["header"],
        help="Does the matrix file have a header row: auto, yes or no (default: auto).",
    )
    read.add_argument(
        "--delimiter",
        type=_delimiter,
        default=READ_DEFAULTS["delimiter"],
        help="Column separator: one character, 'tab' or 'space' (default: detect).",
    )

    test = parser.add_argument_group("test (graph_test)")
    test.add_argument(
        "--metrics", nargs="+", required=True, help="Graph-level metrics to test (required)."
    )
    test.add_argument(
        "--seed", type=_integer(0), required=True, help="Seed of the null model (required)."
    )
    test.add_argument(
        "--null", default=TEST_DEFAULTS["null"], help="Null model (default: %(default)s)."
    )
    test.add_argument(
        "--n-null",
        type=_integer(1),
        default=TEST_DEFAULTS["n_null"],
        help="Number of null replicates (default: %(default)s).",
    )
    test.add_argument(
        "--densities",
        nargs="+",
        type=_density,
        default=TEST_DEFAULTS["densities"],
        help="Density grid, strictly increasing (default: 0.05 to 0.30 in steps of 0.05).",
    )
    test.add_argument(
        "--alternative",
        choices=ALTERNATIVES,
        default=TEST_DEFAULTS["alternative"],
        help="Alternative hypothesis (default: %(default)s).",
    )
    test.add_argument(
        "--correction",
        choices=METHODS,
        default=TEST_DEFAULTS["correction"],
        help="Multiple-comparison correction (default: %(default)s).",
    )
    test.add_argument(
        "--alpha",
        type=_probability,
        default=TEST_DEFAULTS["alpha"],
        help="Significance level (default: %(default)s).",
    )
    test.add_argument(
        "--n-swaps-per-edge",
        type=_integer(1),
        default=TEST_DEFAULTS["n_swaps_per_edge"],
        help="Edge-swap attempts per edge (default: %(default)s).",
    )
    test.add_argument(
        "--binarize",
        action=argparse.BooleanOptionalAction,
        default=TEST_DEFAULTS["binarize"],
        help="Make the thresholded graphs binary (default: %(default)s).",
    )
    test.add_argument(
        "--normalize",
        choices=NORMALIZE,
        default=TEST_DEFAULTS["normalize"],
        help="Weight normalization of a weighted graph (default: %(default)s).",
    )
    test.add_argument(
        "--length",
        choices=LENGTHS,
        default=TEST_DEFAULTS["length"],
        help="Weight-to-length conversion (default: %(default)s).",
    )
    parser.add_argument(
        "--node-metrics",
        nargs="+",
        default=list(DEFAULT_NODE_METRICS),
        help="Node-level metrics, no p-value (default: %(default)s).",
    )

    out = parser.add_argument_group("output")
    out.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory; the result goes to OUTPUT_DIR/dirconn (required).",
    )
    out.add_argument(
        "--participant-label",
        type=_label("sub-"),
        required=True,
        help="Participant label, with or without 'sub-' (required).",
    )
    out.add_argument("--session", type=_label("ses-"), help="Session label (optional).")
    out.add_argument(
        "--datatype",
        choices=BIDS_DATATYPES,
        required=True,
        help="BIDS data type of the source of the matrix, for example dwi or func (required).",
    )
    out.add_argument(
        "--desc", type=_desc, default="graph", help="desc entity (default: %(default)s)."
    )
    out.add_argument("--overwrite", action="store_true", help="Replace an existing result.")
    return parser


# ---------------------------------------------------------------------- run


def _error(message: str) -> int:
    print(f"{PROG}: error: {message}", file=sys.stderr)
    return EXIT_FAILED


def _reason(exc: OSError) -> str:
    return exc.strerror or str(exc)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command.

    Parameters
    ----------
    argv : sequence of str, optional
        The arguments without the program name. Default None: ``sys.argv[1:]``.

    Returns
    -------
    int
        The exit code: 0 or 1. Invalid arguments exit with 2 through argparse.
    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(arguments)
    if "participation_coefficient" in args.node_metrics:
        parser.error(
            "--node-metrics participation_coefficient needs a community partition, and "
            f"{PROG} cannot take one; use dirconn.graph.node_metrics_by_density(..., "
            "communities=...) instead"
        )
    entities = {"sub": args.participant_label}
    if args.session:
        entities["ses"] = args.session
    root = derivative_root(args.output_dir)
    files = graph_result_files(root, entities, datatype=args.datatype, desc=args.desc)
    existing = [p for p in files.all() if p.exists()]
    if existing and not args.overwrite:
        return _error(
            "the result exists: "
            + ", ".join(str(p) for p in existing)
            + ". Give --overwrite to replace it."
        )

    read_arguments = {
        "kind": args.kind,
        "directed": args.directed,
        "triangle": args.triangle,
        "labels": args.labels,
        "lut": args.lut,
        "coord_units": args.coord_units,
        "header": args.header,
        "delimiter": args.delimiter,
    }
    settings = {
        "densities": args.densities,
        "binarize": args.binarize,
        "normalize": args.normalize,
        "length": args.length,
        "seed": args.seed,
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DirconnWarning)
        try:
            graph = read_connectome(args.matrix, **read_arguments)
        except (OSError, UnicodeDecodeError) as exc:
            name = getattr(exc, "filename", None) or args.matrix
            reason = _reason(exc) if isinstance(exc, OSError) else str(exc)
            return _error(f"cannot read {name}: {reason}")
        except GraphInputError as exc:
            return _error(str(exc))
        try:
            nodes = node_metrics_by_density(graph, args.node_metrics, **settings)
            result = graph_test(
                graph,
                args.metrics,
                null=args.null,
                n_null=args.n_null,
                alternative=args.alternative,
                correction=args.correction,
                alpha=args.alpha,
                n_swaps_per_edge=args.n_swaps_per_edge,
                **settings,
            )
        except (GraphInputError, GraphMetricError, NullModelError, ImportError) as exc:
            return _error(str(exc))
    messages = _report_warnings(caught)

    try:
        written = write_graph_result(
            result,
            nodes,
            graph=graph,
            inputs={"matrix": args.matrix, "labels": args.labels, "lut": args.lut},
            root=root,
            entities=entities,
            datatype=args.datatype,
            desc=args.desc,
            command=[PROG, *arguments],
            read_arguments={
                k: str(v) if isinstance(v, Path) else v for k, v in read_arguments.items()
            },
            warnings=messages,
            overwrite=args.overwrite,
        )
    except OSError as exc:
        name = getattr(exc, "filename", None) or files.json.parent
        return _error(f"cannot write {name}: {_reason(exc)}")
    print(f"{PROG}: wrote {written.json}")
    return EXIT_OK


def _report_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    """Print each DirconnWarning once to stderr, re-issue the other warnings, return the texts."""
    messages: list[str] = []
    for item in caught:
        if issubclass(item.category, DirconnWarning):
            text = str(item.message)
            if text not in messages:
                messages.append(text)
                print(f"{PROG}: warning: {text}", file=sys.stderr)
        else:
            warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
    return messages


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
