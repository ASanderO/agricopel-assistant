"""Recuperação semântica e reordenação simples dos chunks."""

import re

from .config import TOP_K


def phrases(text):
    """Cria pares de palavras para priorizar expressões presentes na pergunta."""
    words = re.findall(r"\w+", text.casefold())
    return {(a, b) for a, b in zip(words, words[1:]) if min(len(a), len(b)) >= 4}


def retrieve(question, encoder, collection, documents=None):
    """Busca chunks próximos e retorna no máximo TOP_K resultados.

    documents restringe a consulta aos arquivos do contexto anterior quando
    a pergunta é uma continuação da conversa.
    """
    terms = phrases(question)
    # Se a pergunta for uma continuação, documents contém os PDFs da resposta
    # anterior. O filtro where impede que a nova busca misture outro assunto.
    result = collection.query(
        where={"source": {"$in": documents}} if documents else None,
        query_embeddings=encoder.encode([question], query=True),
        n_results=min(TOP_K * 4 if terms else TOP_K, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    # Cada hit reúne o texto recuperado, o nome do PDF, a página e um score.
    # Esse formato é consumido pelo rag.py e também pela interface Streamlit.
    hits = [
        {**meta, "text": text, "score": 1 - distance}
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]
    # Reserva duas posições para expressões específicas sem perder os melhores
    # resultados semânticos. Mantém a similaridade original para exibição.
    # A busca vetorial encontra textos pelo significado. Esta etapa dá prioridade
    # a até dois chunks que repetem pares de palavras da pergunta, como
    # "comprovante fiscal", para não perder uma regra com termo específico.
    matches = sorted(
        (hit for hit in hits if terms & phrases(hit["text"])),
        key=lambda hit: len(terms & phrases(hit["text"])),
        reverse=True,
    )[:2]
    return (matches + [hit for hit in hits if hit not in matches])[:TOP_K]

