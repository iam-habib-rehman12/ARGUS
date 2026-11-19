"""Fixed rejection codes for pure metadata validation; no I/O or access grant.

This version never examines exception text to infer a cause. The frozen v1
reader still has its original stage-only outcome and closed activation. These
codes can be composed with a future separately reviewed reader, but they grant
no authority to obtain, reopen or reanalyse real metadata buffers.
"""

from __future__ import annotations

from enum import Enum
from functools import wraps

CONTRACT_ID = 'b5-input-admission-diagnostics-v2'
SCHEMA_VERSION = 2


class DiagnosticCode(str, Enum):
    BUFFER_INVALID = 'BUFFER_INVALID'
    PIN_INVALID = 'PIN_INVALID'
    PROVENANCE_INVALID = 'PROVENANCE_INVALID'
    UTF8_INVALID = 'UTF8_INVALID'
    DIGEST_MISMATCH = 'DIGEST_MISMATCH'
    SCHEMA_MISMATCH = 'SCHEMA_MISMATCH'
    CSV_MALFORMED = 'CSV_MALFORMED'
    ROUTING_INVALID = 'ROUTING_INVALID'
    SEMANTICS_INVALID = 'SEMANTICS_INVALID'
    IDENTITY_CONFLICT = 'IDENTITY_CONFLICT'
    MISSING_REQUIRED_CELL = 'MISSING_REQUIRED_CELL'
    ARCHIVE_BINDING_INVALID = 'ARCHIVE_BINDING_INVALID'
    CROSS_DATASET_CONFLICT = 'CROSS_DATASET_CONFLICT'
    INTERNAL_ERROR = 'INTERNAL_ERROR'


class InputAdmissionRejected(ValueError):
    """A fixed, immutable code; no source values, buffers or exception text."""

    __slots__ = ('_code',)

    def __init__(self, code: DiagnosticCode):
        if type(code) is not DiagnosticCode:
            raise TypeError('A fixed DiagnosticCode is required')
        object.__setattr__(self, '_code', code)
        super().__init__(code.value)

    @property
    def code(self) -> DiagnosticCode:
        return self._code

    def __setattr__(self, name, value):
        if name in {'code', '_code', 'args', '__notes__'}:
            raise AttributeError('Diagnostic rejection fields are immutable')
        super().__setattr__(name, value)

    def __delattr__(self, name):
        if name in {'code', '_code', 'args', '__notes__'}:
            raise AttributeError('Diagnostic rejection fields are immutable')
        super().__delattr__(name)

    def add_note(self, note):
        raise AttributeError('Diagnostic rejections accept no caller notes')

    def __str__(self) -> str:
        return diagnostic_code(self).value

    def __repr__(self) -> str:
        return f'InputAdmissionRejected({diagnostic_code(self).value})'


def diagnostic_code(error: BaseException) -> DiagnosticCode:
    """Accept only our exact typed rejection; all other errors are generic."""
    if type(error) is InputAdmissionRejected:
        try:
            code = error.code
        except Exception:
            return DiagnosticCode.INTERNAL_ERROR
        if type(code) is DiagnosticCode:
            return code
    return DiagnosticCode.INTERNAL_ERROR


def diagnostic_failure_record(error: BaseException) -> dict[str, object]:
    """Return fixed fields only, without caller text, identities or counters."""
    return {'schema_version': SCHEMA_VERSION, 'contract_id': CONTRACT_ID,
            'status': 'REJECTED', 'diagnostic_code': diagnostic_code(error).value,
            'source_values_or_exception_text_included': False,
            'access_permission_granted': False}


def sanitize_rejections(function):
    """Expose only fixed codes and discard the internal exception context.

    Re-raise outside the except block so an internal decoding/CSV exception is
    not retained as the public rejection's cause or context. Classification
    uses the exact typed code; unexpected implementation errors remain generic.
    """
    @wraps(function)
    def guarded(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except Exception as error:
            code = diagnostic_code(error)
        raise InputAdmissionRejected(code) from None
    return guarded
