"""Model components."""

from pcmol._compat import check_torch_version

# Fail early and with an actionable message rather than part-way through
# building a Runner. See pcmol/_compat.py.
check_torch_version()

from .transformer import AF2SmilesTransformer, count_parameters  # noqa: E402

__all__ = ["AF2SmilesTransformer", "count_parameters"]
