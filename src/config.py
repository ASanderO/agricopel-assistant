"""Configurações compartilhadas por todos os módulos da aplicação."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Resolve a raiz usando a localização deste arquivo, independentemente de onde
# o comando do Streamlit foi executado.
ROOT = Path(__file__).resolve().parents[1]
# Carrega a chave e outras configurações do arquivo local, sem colocá-las no código.
load_dotenv(ROOT / ".env")
# Pastas de entrada e de persistência do índice vetorial.
DOCUMENTS = ROOT / "data" / "documents"
INDEX = ROOT / "data" / "chroma"
# Permite trocar o modelo por variável de ambiente e mantém um padrão funcional.
MODEL = os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
# Modelo local que transforma texto em vetores.
ENCODER = "intfloat/multilingual-e5-small"
# Quantidade máxima de chunks enviados à etapa de resposta.
TOP_K = 6

