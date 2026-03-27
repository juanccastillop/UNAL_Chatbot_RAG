import os
import json
import math
from typing import List, Dict, Any

import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# =========================
# CONFIGURACIÓN
# =========================

PDF_FOLDER = "data/pdfs"
STORAGE_FOLDER = "storage"

INDEX_PATH = os.path.join(STORAGE_FOLDER, "index.faiss")
DOCS_PATH = os.path.join(STORAGE_FOLDER, "docs.json")

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-base"

CHUNK_SIZE = 800         # caracteres por chunk
CHUNK_OVERLAP = 120      # solapamiento entre chunks


# =========================
# UTILIDADES
# =========================

def ensure_storage_folder() -> None:
    """
    Crea la carpeta de almacenamiento si no existe.
    """
    os.makedirs(STORAGE_FOLDER, exist_ok=True)


def normalize_text(text: str) -> str:
    """
    Limpieza básica de texto extraído del PDF.
    """
    if not text:
        return ""

    text = text.replace("\x00", " ")
    text = text.replace("\r", "\n")
    text = text.replace("\t", " ")

    # Colapsar múltiples espacios
    text = " ".join(text.split())

    return text.strip()


def extract_text_from_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Extrae texto página por página desde un PDF.

    :param pdf_path: ruta del PDF
    :return: lista de páginas con metadatos
    """
    pages_data = []

    reader = PdfReader(pdf_path)
    total_pages = len(reader.pages)

    for i, page in enumerate(reader.pages):
        try:
            raw_text = page.extract_text() or ""
            clean_text = normalize_text(raw_text)

            if clean_text:
                pages_data.append({
                    "source": os.path.basename(pdf_path),
                    "page": i + 1,
                    "total_pages": total_pages,
                    "text": clean_text
                })

        except Exception as e:
            print(f"⚠️ Error leyendo página {i + 1} de {pdf_path}: {e}")

    return pages_data


def split_text_into_chunks(text: str, chunk_size: int, overlap: int) -> List[str]:
    """
    Divide texto en chunks con solapamiento.

    :param text: texto de entrada
    :param chunk_size: tamaño del chunk en caracteres
    :param overlap: solapamiento entre chunks
    :return: lista de chunks
    """
    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += (chunk_size - overlap)

        if start >= len(text):
            break

    return chunks


def build_documents_from_pdfs(pdf_folder: str) -> List[Dict[str, Any]]:
    """
    Lee todos los PDFs de la carpeta y genera chunks con metadatos.

    :param pdf_folder: carpeta donde están los PDFs
    :return: lista de documentos/chunks
    """
    all_docs = []
    chunk_counter = 0

    if not os.path.exists(pdf_folder):
        raise FileNotFoundError(f"No existe la carpeta de PDFs: {pdf_folder}")

    pdf_files = [f for f in os.listdir(pdf_folder) if f.lower().endswith(".pdf")]

    if not pdf_files:
        raise ValueError(f"No se encontraron archivos PDF en: {pdf_folder}")

    print(f"📄 PDFs encontrados: {len(pdf_files)}")

    for pdf_file in pdf_files:
        pdf_path = os.path.join(pdf_folder, pdf_file)
        print(f"\n📘 Procesando: {pdf_file}")

        pages = extract_text_from_pdf(pdf_path)

        if not pages:
            print("   ⚠️ No se pudo extraer texto útil.")
            continue

        doc_chunk_count = 0

        for page_data in pages:
            page_text = page_data["text"]
            page_chunks = split_text_into_chunks(
                text=page_text,
                chunk_size=CHUNK_SIZE,
                overlap=CHUNK_OVERLAP
            )

            for local_chunk_index, chunk_text in enumerate(page_chunks):
                doc = {
                    "chunk_id": chunk_counter,
                    "source": page_data["source"],
                    "page": page_data["page"],
                    "total_pages": page_data["total_pages"],
                    "chunk_index_in_page": local_chunk_index,
                    "text": chunk_text
                }

                all_docs.append(doc)
                chunk_counter += 1
                doc_chunk_count += 1

        print(f"   ✅ Chunks generados: {doc_chunk_count}")

    return all_docs


def prepare_texts_for_embedding(docs: List[Dict[str, Any]], use_e5_format: bool = True) -> List[str]:
    """
    Prepara los textos para embedding.
    E5 funciona mejor con prefijo 'passage:'

    :param docs: lista de documentos
    :param use_e5_format: si usar formato E5
    :return: lista de textos listos para embedding
    """
    texts = []

    for doc in docs:
        text = doc["text"]

        if use_e5_format:
            text = f"passage: {text}"

        texts.append(text)

    return texts


def create_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatL2:
    """
    Crea índice FAISS L2.

    :param embeddings: matriz numpy [n_docs, dim]
    :return: índice FAISS
    """
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index


def save_docs_json(docs: List[Dict[str, Any]], output_path: str) -> None:
    """
    Guarda docs estructurados en JSON.

    :param docs: lista de chunks
    :param output_path: ruta de salida
    """
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)


def print_summary(docs: List[Dict[str, Any]]) -> None:
    """
    Imprime resumen final del corpus.
    """
    sources = {}
    for doc in docs:
        source = doc["source"]
        sources[source] = sources.get(source, 0) + 1

    print("\n" + "=" * 50)
    print("📊 RESUMEN DE INDEXACIÓN")
    print("=" * 50)
    print(f"Total de chunks: {len(docs)}")
    print(f"Total de documentos PDF: {len(sources)}")

    for source, count in sources.items():
        print(f" - {source}: {count} chunks")


# =========================
# MAIN
# =========================

def main():
    print("🚀 Iniciando indexación de PDFs...")
    ensure_storage_folder()

    # 1. Construir corpus
    docs = build_documents_from_pdfs(PDF_FOLDER)

    if not docs:
        raise ValueError("No se generaron chunks a partir de los PDFs.")

    print(f"\n🧠 Cargando modelo de embeddings: {EMBEDDING_MODEL_NAME}")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    # 2. Preparar textos para embedding
    texts = prepare_texts_for_embedding(docs, use_e5_format=True)

    print(f"🔢 Generando embeddings para {len(texts)} chunks...")
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    embeddings = np.array(embeddings).astype("float32")

    # 3. Crear índice FAISS
    print("📦 Construyendo índice FAISS...")
    index = create_faiss_index(embeddings)

    # 4. Guardar artefactos
    print(f"💾 Guardando índice en: {INDEX_PATH}")
    faiss.write_index(index, INDEX_PATH)

    print(f"💾 Guardando metadatos en: {DOCS_PATH}")
    save_docs_json(docs, DOCS_PATH)

    # 5. Resumen
    print_summary(docs)

    print("\n✅ Indexación completada exitosamente.")


if __name__ == "__main__":
    main()