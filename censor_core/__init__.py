from importlib.metadata import PackageNotFoundError, version as _version

from .censor_core import *

try:
    __version__ = _version("censor-core")
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "0.0.0"


def plugin_include_dir() -> str:
    """The folder with censor_style_plugin.h, the interface of custom censor style plugins (add it with -I)."""
    from pathlib import Path
    return str(Path(__file__).resolve().parent / "include")


def plugin_abi_version() -> int:
    """The custom style plugin ABI this censor_core loads (CS_PLUGIN_ABI_VERSION in censor_style_plugin.h)."""
    import re
    from pathlib import Path
    header = Path(plugin_include_dir()) / "censor_style_plugin.h"
    return int(re.search(r"#define CS_PLUGIN_ABI_VERSION (\d+)", header.read_text())[1])
