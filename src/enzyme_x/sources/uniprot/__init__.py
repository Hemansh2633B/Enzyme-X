"""UniProt adapter: accession-based protein enrichment."""

from enzyme_x.sources.uniprot.client import UniProtAdapter, parse_uniprot_entry

__all__ = ["UniProtAdapter", "parse_uniprot_entry"]
