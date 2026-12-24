"""Exceptions raised by the package."""

from __future__ import annotations


class DashboardError(Exception):
    """Base class for all errors raised by this package."""


class ParameterError(DashboardError):
    """A parameter is missing or has an invalid value."""


class DataSourceError(DashboardError):
    """A data source cannot be read or has the wrong format."""
