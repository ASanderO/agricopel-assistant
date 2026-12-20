from sentence_transformers import SentenceTransformer

from .config import ENCODER


class Encoder:
    def __init__(self):
        try:
            self.model = SentenceTransformer(ENCODER, device="cpu", local_files_only=True)
        except OSError:
            self.model = SentenceTransformer(ENCODER, device="cpu")

    def encode(self, texts, *, query=False):
        prefix = "query: " if query else "passage: "
        return self.model.encode(
            [prefix + text for text in texts], normalize_embeddings=True
        ).tolist()

