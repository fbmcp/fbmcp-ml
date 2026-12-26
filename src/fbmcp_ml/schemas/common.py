"""Shared schema types across all fbmcp-ml primitives."""

from enum import StrEnum


class ResultStatus(StrEnum):
    OK = "ok"
    INSUFFICIENT_DATA = "insufficient_data"
