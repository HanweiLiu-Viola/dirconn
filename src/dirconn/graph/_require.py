"""Import guard for the optional networkx dependency."""

from __future__ import annotations

from typing import Any


def require_networkx() -> Any:
    """Return the networkx module.

    Raises
    ------
    ImportError
        If networkx is not installed. Install it with ``pip install dirconn[graph]``.
    """
    try:
        import networkx
    except ImportError:
        raise ImportError(
            "This graph metric needs networkx: install it with `pip install dirconn[graph]`."
        ) from None
    return networkx
