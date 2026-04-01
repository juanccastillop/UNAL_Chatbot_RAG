import os
import json
from typing import List, Dict, Any, Tuple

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

CHUNK_SIZE = 1200        # mejor para contexto documental
CHUNK_OVERLAP = 250      # más solapamiento para no cortar listas/artículos


# =========================
# UTILIDADES
# =========================

def ensure_storage_folder() -> None:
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

    # Quitar múltiples espacios pero conservar cierta legibilidad
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    text = "\n".join(lines)

    # Colapsar espacios repetidos dentro de línea
    text = " ".join(text.split())

    return text.strip()


def extract_text_from_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Extrae texto página por página desde un PDF.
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


def build_full_document_with_page_map(pages: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, int]]]:
    """
    Une todas las páginas en un solo texto continuo y construye un mapa
    para saber aproximadamente en qué página cae cada chunk.

    Retorna:
    - full_text
    - page_map: lista de dicts con {page, start, end}
    """
    full_parts = []
    page_map = []
    cursor = 0

    for page_data in pages:
        page_text = page_data["text"].strip()
        if not page_text:
            continue

        start = cursor
        full_parts.append(page_text)
        cursor += len(page_text)
        end = cursor

        page_map.append({
            "page": page_data["page"],
            "start": start,
            "end": end
        })

        # separador entre páginas
        full_parts.append("\n\n")
        cursor += 2

    full_text = "".join(full_parts).strip()
    return full_text, page_map


def find_page_for_position(position: int, page_map: List[Dict[str, int]]) -> int:
    """
    Dado un índice de posición dentro del texto completo,
    devuelve la página aproximada correspondiente.
    """
    for item in page_map:
        if item["start"] <= position <= item["end"]:
            return item["page"]

    if page_map:
        return page_map[-1]["page"]

    return 1


def split_text_into_chunks(text: str, chunk_size: int, overlap: int) -> List[Dict[str, Any]]:
    """
    Divide texto en chunks con solapamiento, intentando no cortar
    brutalmente en mitad de palabra o frase.

    Retorna lista de dicts:
    - text
    - start_char
    - end_char
    """
    if not text:
        return []

    if len(text) <= chunk_size:
        return [{
            "text": text,
            "start_char": 0,
            "end_char": len(text)
        }]

    chunks = []
    start = 0
    step = chunk_size - overlap

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "start_char": start,
                "end_char": end
            })

        if end >= len(text):
            break

        start += step

    return chunks


def build_documents_from_pdfs(pdf_folder: str) -> List[Dict[str, Any]]:
    """
    Lee todos los PDFs de la carpeta y genera chunks con metadatos.
    ESTA VERSIÓN CHUNKEA POR DOCUMENTO COMPLETO, NO POR PÁGINA AISLADA.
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

        # 1) unir todas las páginas del documento
        full_text, page_map = build_full_document_with_page_map(pages)

        # 2) chunking sobre el documento completo
        doc_chunks = split_text_into_chunks(
            text=full_text,
            chunk_size=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP
        )

        doc_chunk_count = 0

        for local_chunk_index, chunk_data in enumerate(doc_chunks):
            chunk_text = chunk_data["text"]
            start_char = chunk_data["start_char"]

            approx_page = find_page_for_position(start_char, page_map)

            doc = {
                "chunk_id": chunk_counter,
                "source": pdf_file,
                "page": approx_page,  # página aproximada del inicio del chunk
                "total_pages": pages[0]["total_pages"] if pages else "?",
                "chunk_index_in_page": local_chunk_index,
                "text": chunk_text,
                "start_char": chunk_data["start_char"],
                "end_char": chunk_data["end_char"]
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
    """
    texts = []

    for doc in docs:
        text = doc["text"]

        if use_e5_format:
            text = f"passage: {text}"

        texts.append(text)

    return texts


def create_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatL2:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index


def save_docs_json(docs: List[Dict[str, Any]], output_path: str) -> None:
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)


def print_summary(docs: List[Dict[str, Any]]) -> None:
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