"""lensdebug: a debugger for open-weight LLMs."""

__version__ = "0.1.0.dev0"

from .hooks import HookKind, HookPoint
from .sdk import Client

__all__ = ["Client", "HookKind", "HookPoint", "__version__"]
