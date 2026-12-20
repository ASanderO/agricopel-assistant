"""Extração de texto e divisão dos PDFs em chunks pesquisáveis."""

import re

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Mantém blocos com contexto suficiente e alguma sobreposição entre cortes.
splitter = RecursiveCharacterTextSplitter(
    chunk_size=850, chunk_overlap=100, separators=[". ", " ", ""]
)


def chunks(path):
    """Gera pares de texto e metadados para cada fragmento de um PDF.

    O texto será vetorizado. Os metadados guardam arquivo e página para a fonte.
    """
    section = ""
    # O context manager fecha o PDF mesmo quando ocorre um erro.
    with pymupdf.open(path) as pdf:
        for page in pdf:
            # Remove o marcador de encerramento específico dos documentos fornecidos.
            text = page.get_text().split("Fim do documento")[0]
            lines = text.splitlines()
            if not lines:
                raise ValueError(f"Página sem texto em {path.name}")
            if page.number == 0:
                # O título é reaproveitado nos chunks para melhorar a recuperação.
                title = next((s for s in lines if s.isupper() and "MATERIAL" not in s), path.stem)
            body = "\n".join(lines[2:])
            # Divide por cabeçalhos numerados antes de aplicar o splitter de tamanho.
            for block in re.split(r"(?m)(?=^\d+\.\d* )", body):
                if not block.strip():
                    continue
                if re.match(r"^\d+\.\d* ", block):
                    section, _, block = block.partition("\n")
                for part in splitter.split_text(" ".join(block.split())):
                    # A origem permite exibir documento e página na interface.
                    yield f"{title}\n{section}\n{part}", {
                        "source": path.name, "page": page.number + 1
                    }

