"""Clause retrieval on contracts: chunking, BM25 and retrieval scoring (ADR-0013).

Retrieval is measured on its own, before any model writes an explanation, so
that a later failure can be blamed on the search or on the writing, not both.
"""
