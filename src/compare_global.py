# src/compare.py
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Tuple

import numpy as np
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

Provider = Literal["openai", "gemini"]

# -----------------------------
# Constantes (tuning)
# -----------------------------
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

# Thresholds ajustados para notas fiscais / recibos
THRESHOLD_VERY_SIMILAR = 0.97
THRESHOLD_SIMILAR = 0.93


# -----------------------------
# Settings / Environment
# -----------------------------
@dataclass(frozen=True)
class Settings:
    provider: Provider
    api_key: str
    embedding_model: str


def _load_env_from_project_root() -> None:
    """
    Garante que o .env da raiz do projeto seja carregado,
    mesmo quando rodar de outros diretórios.
    """
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env")


def load_settings() -> Settings:
    _load_env_from_project_root()

    provider = os.getenv("ACTIVE_PROVIDER", "").strip().lower()
    if provider not in ("openai", "gemini"):
        raise RuntimeError("ACTIVE_PROVIDER inválido. Use 'openai' ou 'gemini'.")

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        model = os.getenv("OPENAI_EMBEDDING_MODEL", "").strip()
        if not api_key or not model:
            raise RuntimeError("OPENAI_API_KEY / OPENAI_EMBEDDING_MODEL não definidos no .env")
        return Settings(provider="openai", api_key=api_key, embedding_model=model)

    # gemini
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    model = os.getenv("GOOGLE_EMBEDDING_MODEL", "").strip()
    if not api_key or not model:
        raise RuntimeError("GOOGLE_API_KEY / GOOGLE_EMBEDDING_MODEL não definidos no .env")
    return Settings(provider="gemini", api_key=api_key, embedding_model=model)


def build_embeddings(settings: Settings):
    """
    Cria o cliente de embeddings conforme provider.
    """
    if settings.provider == "openai":
        os.environ["OPENAI_API_KEY"] = settings.api_key
        return OpenAIEmbeddings(model=settings.embedding_model)

    os.environ["GOOGLE_API_KEY"] = settings.api_key
    return GoogleGenerativeAIEmbeddings(model=settings.embedding_model)


# -----------------------------
# PDF -> chunks
# -----------------------------
def split_pdf_into_chunks(pdf_path: Path) -> List[str]:
    loader = PyPDFLoader(str(pdf_path))
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)

    return [c.page_content.strip() for c in chunks if c.page_content and c.page_content.strip()]


# -----------------------------
# Similaridade global
# -----------------------------
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def document_embedding(emb, chunks: List[str]) -> np.ndarray:
    """
    Embedding do documento = média dos embeddings dos chunks.
    """
    vectors = emb.embed_documents(chunks)  # -> List[List[float]]
    arr = np.array(vectors, dtype=np.float32)
    return arr.mean(axis=0)


def compare_global(pdf_a: Path, pdf_b: Path) -> float:
    settings = load_settings()
    emb = build_embeddings(settings)

    chunks_a = split_pdf_into_chunks(pdf_a)
    chunks_b = split_pdf_into_chunks(pdf_b)

    if not chunks_a:
        raise RuntimeError(f"PDF A não gerou chunks (texto extraível ausente?): {pdf_a}")
    if not chunks_b:
        raise RuntimeError(f"PDF B não gerou chunks (texto extraível ausente?): {pdf_b}")

    va = document_embedding(emb, chunks_a)
    vb = document_embedding(emb, chunks_b)
    return cosine_similarity(va, vb)


# -----------------------------
# Classificação e mensagem
# -----------------------------
def classify_global(score: float) -> str:
    if score >= THRESHOLD_VERY_SIMILAR:
        return "MUITO_PARECIDO"
    if score >= THRESHOLD_SIMILAR:
        return "PARECIDO"
    return "DIFERENTE"


def global_message(classification: str) -> str:
    messages = {
        "MUITO_PARECIDO": (
            "Os documentos são semanticamente muito parecidos em nível global. "
            "Isso indica forte similaridade de conteúdo, mas não garante que sejam o mesmo documento."
        ),
        "PARECIDO": (
            "Os documentos são semanticamente parecidos em nível global, "
            "porém esta análise não identifica diferenças específicas como valores, datas ou itens."
        ),
        "DIFERENTE": "Os documentos são semanticamente diferentes em nível global.",
    }
    return messages.get(classification, "Classificação desconhecida.")


def build_result(score: float) -> dict:
    classification = classify_global(score)
    return {
        "approach": "GLOBAL_SIMILARITY",
        "score": round(score, 4),
        "classification": classification,
        "message": global_message(classification),
        "config": {
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "thresholds": {
                "MUITO_PARECIDO": f">= {THRESHOLD_VERY_SIMILAR}",
                "PARECIDO": f">= {THRESHOLD_SIMILAR}",
                "DIFERENTE": f"< {THRESHOLD_SIMILAR}",
            },
        },
    }


# -----------------------------
# CLI
# -----------------------------
def parse_args() -> Tuple[Path, Path, bool]:
    import argparse

    p = argparse.ArgumentParser(description="Abordagem 1 — Similaridade Global entre dois PDFs")
    p.add_argument("--a", required=True, help="Caminho do PDF A")
    p.add_argument("--b", required=True, help="Caminho do PDF B")
    p.add_argument("--json", action="store_true", help="Imprime saída em JSON")
    args = p.parse_args()

    return Path(args.a), Path(args.b), bool(args.json)


if __name__ == "__main__":
    pdf_a, pdf_b, as_json = parse_args()

    score = compare_global(pdf_a, pdf_b)
    result = build_result(score)

    if as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(
            f"GLOBAL_SIMILARITY={result['score']:.4f} | "
            f"CLASSIFICATION={result['classification']} | "
            f"MESSAGE={result['message']}"
        )
