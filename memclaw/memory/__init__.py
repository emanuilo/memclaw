"""Memclaw's memory subsystem: the notes, the index and search over them,
and MEMORY.md.

Public:

- `MemoryStore` (notes.py): writes and lists the Markdown notes, the daily
  files under memory/ that are the complete record. `split_entries`
  takes one apart.
- `project_name`, `with_project`, `entry_project`, `same_project` (project.py):
  the project a folder belongs to, and the tag that marks an entry with it.
- `MemoryIndex` (index.py): the SQLite index of the notes (chunks,
  embeddings, FTS5) and of saved images. The only SQLite user here;
  chunking.py splits the notes for it.
- `HybridSearch`, `SearchResult` (search.py): ranks chunks of the notes for
  a query (vector + keyword, recency decay, near-duplicates dropped),
  reading the index through MemoryIndex's methods.
- `Consolidator` (consolidation.py): distills the daily notes into
  MEMORY.md, and is the only code that writes it; `consolidated_through`
  tells how far it got. refs.py checks the references it writes, and lock.py
  keeps two processes from consolidating at once.
- `MemoryVault` (vault.py): the notes and the index opened together, one
  method per one-off `memclaw` command (save, search, index, consolidate).

Other code imports from `memclaw.memory`, not from the modules inside.
"""

from .consolidation import Consolidator, consolidated_through
from .index import MemoryIndex
from .media import PdfMeta, StoredMedia
from .notes import CLIENT_TAG, MemoryStore, split_entries
from .project import entry_project, project_name, same_project, with_project
from .search import HybridSearch, SearchResult
from .vault import MemoryVault

__all__ = [
    "CLIENT_TAG",
    "Consolidator",
    "HybridSearch",
    "MemoryIndex",
    "MemoryStore",
    "MemoryVault",
    "PdfMeta",
    "SearchResult",
    "StoredMedia",
    "consolidated_through",
    "entry_project",
    "project_name",
    "same_project",
    "split_entries",
    "with_project",
]
