import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DOCUMENTS = ROOT / "data" / "documents"
INDEX = ROOT / "data" / "chroma"
MODEL = os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
ENCODER = "intfloat/multilingual-e5-small"
TOP_K = 6

