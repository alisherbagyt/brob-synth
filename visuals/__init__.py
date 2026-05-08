"""Visualization subsystem for brob-synth.

Keep the public API small; prefer imports from modules directly.
"""

from .style import mpl_style, save_figure, set_style

__all__ = ["mpl_style", "save_figure", "set_style"]

