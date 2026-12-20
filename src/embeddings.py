"""Carregamento e uso do modelo local de embeddings.

E5 é a família do modelo de embeddings usado neste projeto. O nome completo
configurado em config.py é intfloat/multilingual-e5-small. Ele recebe uma frase
e devolve uma lista de 384 números que representa o significado dessa frase.
"""

from sentence_transformers import SentenceTransformer

from .config import ENCODER


class Encoder:
    """Converte documentos e perguntas em vetores comparáveis."""

    def __init__(self):
        # SentenceTransformer é a classe que carrega o modelo E5 e executa a
        # transformação de texto em vetor. O modelo fica na CPU neste projeto.
        # local_files_only evita uma tentativa de download quando o modelo já
        # está salvo no cache local do computador.
        try:
            self.model = SentenceTransformer(ENCODER, device="cpu", local_files_only=True)
        except OSError:
            # Na primeira execução, ou quando o cache foi removido, permite que
            # o Sentence Transformers baixe os arquivos do modelo.
            self.model = SentenceTransformer(ENCODER, device="cpu")

    def encode(self, texts, *, query=False):
        """Retorna um vetor normalizado para cada texto recebido.

        query=True é usado para a pergunta do usuário. query=False é usado
        para os trechos dos PDFs armazenados no banco vetorial.
        """
        prefix = "query: " if query else "passage: "
        # O E5 foi treinado para receber passage: em documentos e query: em
        # perguntas. O prefixo ajuda o modelo a aproximar consulta e passagem
        # que representam o mesmo assunto.
        return self.model.encode(
            [prefix + text for text in texts], normalize_embeddings=True
        ).tolist()

