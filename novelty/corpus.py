"""Reference corpus: load documents, embed them, and do nearest-neighbor search.

The corpus is the external reference set that grounds axis 1 (retrieval novelty)
and axis 2 (combinatorial novelty). Two ways to populate it:

* ``Corpus.load_seed()``            — a small bundled research-idea corpus, so the
  repo runs end-to-end with no network.
* ``Corpus.from_semantic_scholar()``— pull real abstracts on your machine to
  scale the reference set to thousands of papers.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from .embeddings import EmbeddingBackend

CACHE_VERSION = 1  # bump if the embedding/fingerprint scheme changes

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
S2_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"


@dataclass
class Document:
    id: str
    title: str
    abstract: str = ""
    year: Optional[int] = None

    @property
    def text(self) -> str:
        """Title + abstract, the unit we embed and mine concepts from."""
        return (self.title.strip() + ". " + self.abstract.strip()).strip()


@dataclass
class Corpus:
    documents: List[Document] = field(default_factory=list)
    source_path: Optional[str] = None       # where the corpus was loaded from, if any
    _embeddings: Optional[np.ndarray] = None
    _backend: Optional[EmbeddingBackend] = None
    _ref_nn_sims: Optional[np.ndarray] = None

    # ---- construction -----------------------------------------------------
    @classmethod
    def load_seed(cls, path: Optional[os.PathLike] = None) -> "Corpus":
        path = Path(path) if path else DATA_DIR / "seed_corpus.json"
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        docs = [
            Document(
                id=str(d.get("id", i)),
                title=d.get("title", ""),
                abstract=d.get("abstract", ""),
                year=d.get("year"),
            )
            for i, d in enumerate(raw)
        ]
        return cls(documents=docs, source_path=str(path))

    @classmethod
    def from_semantic_scholar(
        cls,
        query: str,
        limit: int = 200,
        fields: str = "title,abstract,year",
        api_key: Optional[str] = None,
        pause: float = 3.0,
        max_retries: int = 6,
        verbose: bool = True,
    ) -> "Corpus":
        """Fetch real abstracts from the Semantic Scholar Graph API.

        The keyless endpoint uses a shared rate-limit pool and returns HTTP 429 on
        bursts, so this retries with exponential backoff (honoring ``Retry-After``)
        and paces requests. It's slow but reliable. For faster, higher limits get a
        free API key (https://www.semanticscholar.org/product/api) and pass it as
        ``api_key`` or via the ``S2_API_KEY`` environment variable.
        """
        import random
        import requests

        headers = {"x-api-key": api_key} if api_key else {}
        session = requests.Session()
        docs: List[Document] = []
        page_size = min(100, limit)

        for offset in range(0, limit, page_size):
            params = {
                "query": query,
                "offset": offset,
                "limit": min(page_size, limit - offset),
                "fields": fields,
            }
            data = None
            for attempt in range(max_retries):
                try:
                    resp = session.get(S2_SEARCH_URL, params=params, headers=headers, timeout=30)
                except requests.RequestException as e:
                    wait = pause * (2 ** attempt) + random.uniform(0, 1)
                    if verbose:
                        print(f"    network error ({e}); retry in {wait:.0f}s")
                    time.sleep(wait)
                    continue
                if resp.status_code == 429:
                    wait = float(resp.headers.get("Retry-After", pause * (2 ** attempt)))
                    wait += random.uniform(0, 1)
                    if verbose:
                        print(f"    rate-limited (429); backing off {wait:.0f}s "
                              f"[attempt {attempt + 1}/{max_retries}]")
                    time.sleep(wait)
                    continue
                if resp.status_code >= 500:
                    wait = pause * (2 ** attempt) + random.uniform(0, 1)
                    if verbose:
                        print(f"    server error ({resp.status_code}); retry in {wait:.0f}s")
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                data = resp.json().get("data", [])
                break

            if data is None:
                raise RuntimeError(
                    f"Semantic Scholar kept rate-limiting after {max_retries} retries. "
                    "Wait a few minutes, lower --per-query, or use a free S2 API key."
                )
            if not data:
                break  # no more results for this query

            for p in data:
                if not p.get("abstract"):
                    continue
                docs.append(
                    Document(
                        id=str(p.get("paperId", len(docs))),
                        title=p.get("title") or "",
                        abstract=p.get("abstract") or "",
                        year=p.get("year"),
                    )
                )
            time.sleep(pause)  # pace requests to stay under the shared limit
        return cls(documents=docs)

    @classmethod
    def from_arxiv(
        cls,
        query: str,
        limit: int = 200,
        pause: float = 3.0,
        max_retries: int = 5,
        verbose: bool = True,
    ) -> "Corpus":
        """Fetch abstracts from the arXiv API (keyless, no per-second throttling).

        A reliable alternative to Semantic Scholar's rate-limited keyless endpoint.
        arXiv asks callers to make at most one request every ~3 seconds, which the
        default ``pause`` respects. Returns title + abstract + year per paper.
        """
        import random
        import xml.etree.ElementTree as ET
        import requests

        ns = {"a": "http://www.w3.org/2005/Atom"}
        base = "http://export.arxiv.org/api/query"
        session = requests.Session()
        docs: List[Document] = []
        page_size = min(100, limit)

        for start in range(0, limit, page_size):
            params = {
                "search_query": f"all:{query}",
                "start": start,
                "max_results": min(page_size, limit - start),
                "sortBy": "relevance",
                "sortOrder": "descending",
            }
            text = None
            for attempt in range(max_retries):
                try:
                    resp = session.get(base, params=params, timeout=30)
                    resp.raise_for_status()
                    text = resp.text
                    break
                except requests.RequestException as e:
                    wait = pause * (2 ** attempt) + random.uniform(0, 1)
                    if verbose:
                        print(f"    arxiv error ({e}); retry in {wait:.0f}s")
                    time.sleep(wait)
            if text is None:
                raise RuntimeError(f"arXiv request failed after {max_retries} retries.")

            entries = ET.fromstring(text).findall("a:entry", ns)
            if not entries:
                break
            for e in entries:
                title = " ".join((e.findtext("a:title", "", ns) or "").split())
                summary = " ".join((e.findtext("a:summary", "", ns) or "").split())
                if not summary:
                    continue
                published = e.findtext("a:published", "", ns) or ""
                year = int(published[:4]) if published[:4].isdigit() else None
                doc_id = e.findtext("a:id", "", ns) or str(len(docs))
                docs.append(Document(id=doc_id, title=title, abstract=summary, year=year))
            time.sleep(pause)  # arXiv requests one call per ~3s
        return cls(documents=docs)

    # ---- embedding + search ----------------------------------------------
    def texts(self) -> List[str]:
        return [d.text for d in self.documents]

    def _fingerprint(self, backend: EmbeddingBackend, texts: Sequence[str]) -> str:
        """Identity of (backend + corpus content); cache is valid iff it matches."""
        h = hashlib.sha1()
        h.update(f"v{CACHE_VERSION}|{backend.name}|{len(texts)}|".encode())
        for t in texts:
            h.update(t.encode("utf-8", "ignore"))
            h.update(b"\x00")
        return h.hexdigest()

    def default_cache_path(self) -> Optional[str]:
        """Derive an ``.embcache.npz`` path next to the source file, if known."""
        if not self.source_path:
            return None
        p = Path(self.source_path)
        return str(p.with_suffix(".embcache.npz"))

    def build_index(
        self,
        backend: EmbeddingBackend,
        cache_path: Optional[str] = None,
        use_cache: bool = True,
        verbose: bool = False,
    ) -> "Corpus":
        """Fit the backend and embed every document, caching the embeddings.

        The slow part on a real run is embedding thousands of abstracts with
        SPECTER; that pass is skipped when a cache written by the *same backend*
        over the *same corpus* is found. The backend is still (cheaply) re-fit so
        query-time encoding works. Pass ``cache_path`` to override the location,
        or ``use_cache=False`` to always recompute.
        """
        texts = self.texts()
        if not texts:
            raise ValueError("Corpus is empty; nothing to index.")

        backend.fit(texts)          # cheap for TF-IDF, a no-op for SPECTER
        self._backend = backend
        fp = self._fingerprint(backend, texts)
        path = cache_path or (self.default_cache_path() if use_cache else None)

        if path and use_cache and os.path.exists(path):
            try:
                data = np.load(path, allow_pickle=False)
                if str(data["fingerprint"]) == fp:
                    self._embeddings = data["embeddings"].astype(np.float32)
                    if verbose:
                        print(f"[cache] loaded {len(texts)} embeddings from {path}")
                    return self
                elif verbose:
                    print(f"[cache] stale ({path}); recomputing")
            except Exception as e:  # corrupt/incompatible cache -> recompute
                if verbose:
                    print(f"[cache] unreadable ({e}); recomputing")

        if verbose:
            print(f"[cache] embedding {len(texts)} documents with {backend.name} ...")
        self._embeddings = backend.encode(texts)

        if path and use_cache:
            try:
                os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                np.savez_compressed(
                    path, embeddings=self._embeddings, fingerprint=np.str_(fp)
                )
                if verbose:
                    print(f"[cache] saved embeddings to {path}")
            except Exception as e:
                if verbose:
                    print(f"[cache] could not save ({e}); continuing without cache")
        return self

    @property
    def embeddings(self) -> np.ndarray:
        if self._embeddings is None:
            raise RuntimeError("Call build_index(backend) before searching.")
        return self._embeddings

    @property
    def backend(self) -> EmbeddingBackend:
        if self._backend is None:
            raise RuntimeError("Call build_index(backend) first.")
        return self._backend

    def reference_nn_sims(self) -> np.ndarray:
        """Each corpus doc's similarity to its nearest *other* doc.

        This is the corpus's intrinsic "how close do things sit" distribution. We
        use it to calibrate axis 1: embedding spaces like SPECTER put related items
        at high absolute cosine (0.8+), so a raw ``1 - max_sim`` compresses all
        ideas into a narrow band. Comparing an idea's nearest-neighbour similarity
        against *this* distribution recovers spread on the space's own scale.
        Computed once, in memory-safe row blocks.
        """
        if self._ref_nn_sims is None:
            E = self.embeddings
            n = len(E)
            out = np.empty(n, dtype=np.float32)
            step = 512
            for i in range(0, n, step):
                block = E[i : i + step] @ E.T          # (b, n) cosine (normalized)
                for r in range(block.shape[0]):
                    block[r, i + r] = -np.inf           # exclude self-match
                out[i : i + step] = block.max(axis=1)
            self._ref_nn_sims = out
        return self._ref_nn_sims

    def nearest(self, query_vec: np.ndarray, k: int = 5):
        """Return the k most cosine-similar documents.

        Vectors are L2-normalized, so cosine similarity == dot product.
        Returns a list of ``(Document, similarity)`` sorted high→low.
        """
        sims = self.embeddings @ np.asarray(query_vec, dtype=np.float32).ravel()
        k = min(k, len(sims))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [(self.documents[i], float(sims[i])) for i in top]

    def __len__(self) -> int:
        return len(self.documents)
