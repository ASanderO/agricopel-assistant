from hashlib import sha256

import chromadb

from .config import DOCUMENTS, ENCODER, INDEX
from .ingestion import chunks


def fingerprint():
    return tuple(
        (p.name, sha256(p.read_bytes()).hexdigest())
        for p in sorted(DOCUMENTS.glob("*.pdf"))
    )


def sync(files, encoder):
    if not files:
        raise ValueError("Nenhum PDF em data/documents.")
    client = chromadb.PersistentClient(path=str(INDEX))
    collection = client.get_or_create_collection(
        "politicas_v1", embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
    )
    current = collection.get(include=["metadatas"])
    old = set(current["ids"])
    wanted = set()
    for name, digest in files:
        version = sha256(f"{name}:{digest}:{ENCODER}".encode()).hexdigest()
        existing = {key for key in old if key.startswith(version + "-")}
        if existing:
            wanted.update(existing)
            continue
        texts, metadata = zip(*chunks(DOCUMENTS / name))
        ids = [f"{version}-{i}" for i in range(len(texts))]
        wanted.update(ids)
        collection.upsert(
            ids=ids, documents=list(texts), metadatas=list(metadata),
            embeddings=encoder.encode(texts),
        )
    if old - wanted:
        collection.delete(ids=list(old - wanted))
    return collection

