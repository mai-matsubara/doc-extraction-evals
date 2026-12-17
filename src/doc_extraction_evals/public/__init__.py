"""Importers that convert public datasets into the document-set layout (ADR-0010).

Nothing here downloads data. Each importer reads files the user has already
downloaded, under the dataset's own license, and writes ``manifest.jsonl``,
``docs/`` and ``gold/`` like the synthetic generator does.
"""
