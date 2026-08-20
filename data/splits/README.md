# Versioned split definitions

This directory stores frozen split assignments and split metadata after the
Day 6 protocol is approved. Split files must be derived from a named manifest
version and must record their own SHA-256 hash.

Windows are never independently assigned to splits. Every derived window must
inherit the split of its original recording or the largest verified lineage
group available.

No split file exists yet because acquisition, manifest construction, and the
dataset audit have not occurred.
