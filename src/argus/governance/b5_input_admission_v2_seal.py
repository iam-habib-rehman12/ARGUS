"""Pending v2 authority seal; populate only from an actual direct human approval.

Excluded from request hashes to avoid a circular approval/request digest.
Included in clean-source preflight. Setting a caller flag cannot alter it.
After any authorized invocation, the operator seals both source copies and
records source closure without reopening runtime evidence.
"""

APPROVAL_SHA256 = '893fc032464789198cdcf7efbe6c97b0f14ada179fa0c39cd91d4265c39d459c'
EXECUTION_CLOSED = False
