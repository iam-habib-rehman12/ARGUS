"""Pending v2 authority seal; populate only from an actual direct human approval.

Excluded from request hashes to avoid a circular approval/request digest.
Included in clean-source preflight. Setting a caller flag cannot alter it.
After any authorized invocation, the operator seals both source copies and
records source closure without reopening runtime evidence.
"""

APPROVAL_SHA256 = None
EXECUTION_CLOSED = False
