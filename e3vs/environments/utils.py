"""Backwards-compatible re-exports.

The camera FOV test now lives in :mod:`camera_geometry` (the single source of
truth for the camera convention). It is re-exported here so existing imports
``from .utils import is_point_in_fov`` keep working.
"""
from .camera_geometry import is_point_in_fov

__all__ = ["is_point_in_fov"]
