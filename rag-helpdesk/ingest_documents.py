import os
import pickle
import faiss
import numpy as np
from tqdm import tqdm
from bs4 import BeautifulSoup
from docx import Document
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer

# Пути
DOCS_DIR = "documents"
INDEX_PATH = "data/index.faiss"
DOCS_PATH = "data/docs.pkl"

# Создаём папку data, если нет
os.makedirs("data", exist_ok=True)

# Модель эмбеддингов
model = SentenceTransformer("all-MiniLM-L6-v2")

documents = []
embeddings = []

def read_txt(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()

def read_html(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "html.parser")
        return soup.get_text()

def read_docx(filepath):
    doc = Document(filepath)
    return "\n".join([para.text for para in doc.paragraphs])

def read_pdf(filepath):
    text = ""
    with open(filepath, "rb") as f:
        reader = PdfReader(f)
        for page in reader.pages:
            text += page.extract_text() or ""
    return text

# Расширения и обработчики
readers = {
    ".txt": read_txt,
    ".html": read_html,
    ".htm": read_html,
    ".docx": read_docx,
    ".pdf": read_pdf
}

print(f"📂 Чтение документов из папки: {DOCS_DIR}")

for filename in tqdm(os.listdir(DOCS_DIR)):
    ext = os.path.splitext(filename)[1].lower()
    reader = readers.get(ext)

    if reader is None:
        continue  # игнорируем неподдерживаемые форматы

    filepath = os.path.join(DOCS_DIR, filename)
    try:
        content = reader(filepath)
        if content.strip():
            documents.append(content)
            vec = model.encode(content)
            embeddings.append(vec)
    except Exception as e:
        print(f"⚠️ Ошибка при чтении {filename}: {e}")

if not documents:
    print("❌ Нет документов для индексирования. Положи файлы в папку 'documents'")
    exit()

# Создаём FAISS индекс
dimension = len(embeddings[0])
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings).astype("float32"))

# Сохраняем
faiss.write_index(index, INDEX_PATH)
with open(DOCS_PATH, "wb") as f:
    pickle.dump(documents, f)

print(f"✅ Индекс создан: {len(documents)} документов")
print(f"💾 Сохранено в: {INDEX_PATH}")
