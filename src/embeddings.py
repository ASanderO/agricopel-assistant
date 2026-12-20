"""Carregamento e uso do modelo local de embeddings."""

from sentence_transformers import SentenceTransformer

from .config import ENCODER


class Encoder:
    """Converte documentos e perguntas em vetores comparáveis."""

    def __init__(self):
        # Usa arquivos já baixados quando possível para acelerar a inicialização.
        try:
            self.model = SentenceTransformer(ENCODER, device="cpu", local_files_only=True)
        except OSError:
            # Na primeira execução, permite que a biblioteca baixe o modelo.
            self.model = SentenceTransformer(ENCODER, device="cpu")

    def encode(self, texts, *, query=False):
        """Codifica textos como listas de números normalizadas."""
        prefix = "query: " if query else "passage: "
        # O E5 diferencia o uso do texto como documento e como consulta.
        return self.model.encode(
            [prefix + text for text in texts], normalize_embeddings=True
        ).tolist()

