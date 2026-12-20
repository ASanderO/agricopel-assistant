"""Persistência e atualização incremental do banco vetorial."""

from hashlib import sha256

import chromadb

from .config import DOCUMENTS, ENCODER, INDEX
from .ingestion import chunks


def fingerprint():
    """Retorna nome e hash de cada PDF disponível."""
    return tuple(
        (p.name, sha256(p.read_bytes()).hexdigest())
        for p in sorted(DOCUMENTS.glob("*.pdf"))
    )


def sync(files, encoder):
    """Sincroniza os PDFs com a coleção e devolve a coleção pronta."""
    if not files:
        raise ValueError("Nenhum PDF em data/documents.")
    # PersistentClient mantém os vetores em data/chroma entre execuções.
    client = chromadb.PersistentClient(path=str(INDEX))
    collection = client.get_or_create_collection(
        "politicas_v1", embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
    )
    # Os IDs existentes são suficientes para decidir o que será reaproveitado.
    current = collection.get(include=["metadatas"])
    old = set(current["ids"])
    wanted = set()
    for name, digest in files:
        version = sha256(f"{name}:{digest}:{ENCODER}".encode()).hexdigest()
        # A versão depende do arquivo e do encoder usado para gerar os vetores.
        existing = {key for key in old if key.startswith(version + "-")}
        if existing:
            wanted.update(existing)
            continue
        # Só documentos novos ou modificados passam por extração e embedding.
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

