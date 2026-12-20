"""Recuperação semântica e reordenação simples dos chunks."""

import re

from .config import TOP_K


def phrases(text):
    """Cria pares de palavras para priorizar expressões presentes na pergunta."""
    words = re.findall(r"\w+", text.casefold())
    return {(a, b) for a, b in zip(words, words[1:]) if min(len(a), len(b)) >= 4}


def retrieve(question, encoder, collection, documents=None):
    """Busca chunks próximos e retorna no máximo TOP_K resultados."""
    terms = phrases(question)
    # O filtro restringe uma continuação aos documentos do contexto ativo.
    result = collection.query(
        where={"source": {"$in": documents}} if documents else None,
        query_embeddings=encoder.encode([question], query=True),
        n_results=min(TOP_K * 4 if terms else TOP_K, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    # Organiza o retorno em um formato simples para o RAG e para a interface.
    hits = [
        {**meta, "text": text, "score": 1 - distance}
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]
    # Reserva duas posições para expressões específicas sem perder os melhores
    # resultados semânticos. Mantém a similaridade original para exibição.
    # Traz até dois resultados com correspondência lexical para complementar
    # a similaridade semântica.
    matches = sorted(
        (hit for hit in hits if terms & phrases(hit["text"])),
        key=lambda hit: len(terms & phrases(hit["text"])),
        reverse=True,
    )[:2]
    return (matches + [hit for hit in hits if hit not in matches])[:TOP_K]

