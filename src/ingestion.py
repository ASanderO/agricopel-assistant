import re

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=850, chunk_overlap=100, separators=[". ", " ", ""]
)


def chunks(path):
    section = ""
    with pymupdf.open(path) as pdf:
        for page in pdf:
            text = page.get_text().split("Fim do documento")[0]
            lines = text.splitlines()
            if not lines:
                raise ValueError(f"Página sem texto em {path.name}")
            if page.number == 0:
                title = next((s for s in lines if s.isupper() and "MATERIAL" not in s), path.stem)
            body = "\n".join(lines[2:])
            for block in re.split(r"(?m)(?=^\d+\.\d* )", body):
                if not block.strip():
                    continue
                if re.match(r"^\d+\.\d* ", block):
                    section, _, block = block.partition("\n")
                for part in splitter.split_text(" ".join(block.split())):
                    yield f"{title}\n{section}\n{part}", {
                        "source": path.name, "page": page.number + 1
                    }

