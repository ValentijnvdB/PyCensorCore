from importlib.metadata import PackageNotFoundError, version as _version

from .censor_core import *

try:
    __version__ = _version("censor-core")
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "0.0.0"
