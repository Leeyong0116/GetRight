"""Build the index: chunks.jsonl and award_chunks.jsonl into PostgreSQL (dense) and BM25 (sparse).

    python -m src.indexing.build              # skips if nothing changed
    python -m src.indexing.build --force      # rebuild anyway (stored vectors still reused)
    python -m src.indexing.build --reembed    # rebuild and embed every chunk again

Steps: embed the content of new or changed chunks with bge-m3 (then release
the GPU), upsert the rows into PostgreSQL, delete rows from older builds,
build and save the two BM25 indexes, write a manifest.

Statutes and Industrial Court awards (milestone A2) share the table but get
separate BM25 indexes: BM25 scores depend on the whole indexed set, so a
shared index would move statute retrieval (see src/indexing/bm25.py).

A stored vector is reused when the chunk's content and the embedding model
are unchanged, so adding awards leaves the statute vectors exactly as they
were. Statutes and awards are embedded in separate calls: bge-m3 batches its
input by length, and a mixed list would change the statute batches.

The index version is a hash of chunks.jsonl (and award_chunks.jsonl when
awards are indexed). It is stored on every row and in the manifest, so any
retrieved chunk can be traced to the exact corpus build that produced it.
The frontend can keep it with saved chat history to spot citations made
against an older corpus.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from src.indexing.bm25 import Bm25Index
from src.indexing.store import chunk_row


def index_version(chunks_path: str | Path, award_chunks_path: str | Path | None = None) -> str:
    """Hash of the chunk file(s). Without awards it is the same hash as before A2."""
    digest = hashlib.sha256(Path(chunks_path).read_bytes())
    if award_chunks_path is not None:
        digest.update(b"\0award_chunks.jsonl\0")
        digest.update(Path(award_chunks_path).read_bytes())
    return digest.hexdigest()[:12]


def _load_chunks(chunks_path: Path) -> list[dict]:
    with chunks_path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def build_index(
    chunks_path: str | Path,
    embedder,
    store,
    bm25_dir: str | Path,
    manifest_path: str | Path,
    model: str,
    force: bool = False,
    award_chunks_path: str | Path | None = None,
    award_bm25_dir: str | Path | None = None,
    reembed: bool = False,
) -> dict:
    chunks_path, bm25_dir, manifest_path = Path(chunks_path), Path(bm25_dir), Path(manifest_path)
    if award_chunks_path is not None and award_bm25_dir is None:
        raise ValueError("award_bm25_dir is needed when award chunks are indexed")
    version = index_version(chunks_path, award_chunks_path)
    statutes = _load_chunks(chunks_path)
    awards = _load_chunks(Path(award_chunks_path)) if award_chunks_path is not None else []
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    store.ensure_schema()
    bm25_files = [bm25_dir / "chunks.json"] + ([Path(award_bm25_dir) / "chunks.json"] if awards else [])
    if (
        not force
        and previous.get("index_version") == version
        and store.count(version) == len(statutes) + len(awards)
        and all(path.exists() for path in bm25_files)
    ):
        return {**previous, "skipped": True}

    # Reuse a stored vector only for the same content under the same model.
    stored = {}
    if not reembed and previous.get("embedding_model") == model:
        stored = store.stored_vectors([c["chunk_id"] for c in statutes + awards])
    vectors: dict[str, tuple] = {c["chunk_id"]: stored[c["chunk_id"]][1:] for c in statutes + awards
                                 if c["chunk_id"] in stored and stored[c["chunk_id"]][0] == c["content"]}
    reused = len(vectors)  # before embedding: so far `vectors` holds only the reused ones
    started = time.perf_counter()
    try:
        for group in (statutes, awards):  # separate calls: the statute batches stay as they were
            todo = [c for c in group if c["chunk_id"] not in vectors]
            if todo:
                dense, sparse = embedder.encode([c["content"] for c in todo])  # content only (CP1 schema)
                vectors.update({c["chunk_id"]: (d, s) for c, d, s in zip(todo, dense, sparse)})
    finally:
        embedder.close()
    embed_seconds = round(time.perf_counter() - started, 1)

    store.upsert([chunk_row(c, *vectors[c["chunk_id"]], version) for c in statutes + awards])
    removed = store.delete_other_versions(version)
    Bm25Index.build(statutes).save(bm25_dir)
    if awards:
        Bm25Index.build(awards).save(award_bm25_dir)

    first = next(iter(vectors.values()), ([],))[0]
    manifest = {
        "index_version": version,
        "chunks": len(statutes) + len(awards),
        "statute_chunks": len(statutes),
        "award_chunks": len(awards),
        "embedding_model": model,
        "embedding_dim": len(first),
        "reused_vectors": reused,
        "embedded_vectors": len(statutes) + len(awards) - reused,
        "embed_seconds": embed_seconds,
        "removed_stale_rows": removed,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "skipped": False,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="rebuild even if nothing changed")
    parser.add_argument("--reembed", action="store_true", help="embed every chunk again (no reuse)")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    from src.indexing.embed import BgeM3Embedder
    from src.indexing.store import ChunkStore, connect

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    settings = config["indexing"]
    chunks_path = Path(config["corpus"]["processed_dir"]) / "chunks.jsonl"
    award_path = Path(config["corpus"]["processed_dir"]) / "award_chunks.jsonl"
    with connect(config) as conn:
        manifest = build_index(
            chunks_path,
            BgeM3Embedder(settings["embedding_model"], settings["embed_batch_size"]),
            ChunkStore(conn, settings["embedding_dim"]),
            settings["bm25_dir"],
            settings["manifest_path"],
            model=settings["embedding_model"],
            force=args.force,
            award_chunks_path=award_path if award_path.exists() else None,
            award_bm25_dir=settings["award_bm25_dir"],
            reembed=args.reembed,
        )
    if manifest["skipped"]:
        print(f"index {manifest['index_version']} is up to date ({manifest['chunks']} chunks); nothing to do")
    else:
        print(
            f"built index {manifest['index_version']}: {manifest['chunks']} chunks "
            f"({manifest['statute_chunks']} statute, {manifest['award_chunks']} award), "
            f"{manifest['embedding_dim']}-dim, {manifest['reused_vectors']} vectors reused, "
            f"{manifest['embedded_vectors']} embedded in {manifest['embed_seconds']}s, "
            f"{manifest['removed_stale_rows']} stale rows removed"
        )


if __name__ == "__main__":
    main()
