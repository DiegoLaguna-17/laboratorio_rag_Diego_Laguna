# RAG Gemini Chroma

Prototipo local RAG con FastAPI, Streamlit, Chroma, Redis, Gemini, OCR local con Tesseract y soporte para PDF, imagen, TXT y Word.

## Arquitectura

- `backend`: API FastAPI para carga, extraccion, chunking, embeddings, busqueda y chat RAG.
- `frontend`: UI Streamlit con carga de documentos, revision de chunks y chat.
- `chroma`: base vectorial persistente con coleccion `rag_documents`.
- `redis`: memoria conversacional por `session_id`.
- `data/uploads`: archivos cargados.
- `data/chroma`: datos persistentes de Chroma.

## Requisitos

- Docker Desktop o Docker Engine con Docker Compose.
- Una clave de Google AI Studio para Gemini.
- VS Code recomendado con extensiones de Python y Docker.

## Configuracion

```bash
cd rag-gemini-chroma
cp .env.example .env
```

Edita `.env`:

```env
GOOGLE_API_KEY=tu_clave_google
GEMINI_EMBEDDING_MODEL=models/text-embedding-004
GEMINI_CHAT_MODEL=gemini-2.0-flash
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
MAX_HISTORY_MESSAGES=8
```

No pongas claves en el codigo fuente. El backend lee `GOOGLE_API_KEY` desde variables de entorno.

## Ejecucion

```bash
docker compose up --build
```

Servicios:

- Streamlit: http://localhost:8501
- FastAPI docs: http://localhost:9000/docs
- Chroma interno: `http://chroma:8000`
- Redis interno: `redis://redis:6379/0`

## Uso

1. Abre http://localhost:8501.
2. En `Cargar documentos`, sube uno o varios archivos PDF, PNG, JPG, TXT o DOCX.
3. Presiona `Procesar`.
4. En `Documentos cargados`, revisa el inventario.
5. En `Revisar chunks`, selecciona un documento y valida texto, pagina, chunk y metadata.
6. En `Chat RAG`, escribe una pregunta, ajusta `top_k` y usa un `session_id`.
7. Revisa respuesta, fuentes y chunks recuperados.
8. Usa `Limpiar memoria` para borrar el historial de la sesion actual en Redis.

## Endpoints

- `GET /health`
- `POST /upload`
- `GET /documents`
- `GET /chunks`
- `POST /query`
- `DELETE /memory/{session_id}`
- `DELETE /collection`

## Ejemplos curl

Health:

```bash
curl http://localhost:9000/health
```

Cargar un TXT:

```bash
curl -X POST http://localhost:9000/upload \
  -F "files=@./ejemplo.txt"
```

Cargar varios documentos:

```bash
curl -X POST http://localhost:9000/upload \
  -F "files=@./documento.pdf" \
  -F "files=@./notas.docx"
```

Listar documentos:

```bash
curl http://localhost:9000/documents
```

Listar chunks de todos los documentos:

```bash
curl http://localhost:9000/chunks
```

Listar chunks de un documento:

```bash
curl "http://localhost:9000/chunks?document_id=DOCUMENT_ID"
```

Preguntar:

```bash
curl -X POST http://localhost:9000/query \
  -H "Content-Type: application/json" \
  -d "{\"question\":\"Resume el documento\",\"session_id\":\"demo\",\"top_k\":4}"
```

Limpiar memoria:

```bash
curl -X DELETE http://localhost:9000/memory/demo
```

Vaciar coleccion vectorial:

```bash
curl -X DELETE http://localhost:9000/collection
```

## Detalles de implementacion

### Extraccion

`backend/app/loaders.py` usa:

- PyMuPDF para PDFs con texto.
- Tesseract local cuando una pagina PDF no tiene texto.
- Pillow + Tesseract para imagenes.
- `python-docx` para Word.
- Lectura UTF-8 tolerante para TXT.

La clase `OCRProvider` permite reemplazar Tesseract sin tocar el flujo de ingesta.

### Chunking

`backend/app/chunking.py` genera chunks configurables por `.env`:

- `CHUNK_SIZE=1000`
- `CHUNK_OVERLAP=200`

Cada chunk conserva:

- `document_id`
- `filename`
- `file_type`
- `page` (`0` cuando no aplica)
- `chunk_number`
- `upload_date`
- `stored_path`

### Gemini

`backend/app/embeddings.py` define una interfaz `AIProvider` y una implementacion `GeminiProvider` para:

- embeddings con `models/text-embedding-004`
- respuestas con `gemini-2.0-flash`

El objetivo es que el resto del sistema no dependa directamente del SDK de Gemini.

### Chroma

`backend/app/vectorstore.py` usa `chromadb.HttpClient` contra el servicio `chroma` de Docker Compose. La coleccion se crea como `rag_documents`.

### Redis

`backend/app/memory.py` guarda mensajes en listas Redis con claves:

```text
rag:memory:{session_id}
```

El backend recupera los ultimos mensajes configurados por `MAX_HISTORY_MESSAGES`.

## Cambiar Gemini por Azure OpenAI u OpenAI

1. Crea una nueva clase que implemente `AIProvider` en `backend/app/embeddings.py`.
2. Implementa:
   - `embed_documents`
   - `embed_query`
   - `generate_answer`
3. Agrega variables al `.env`, por ejemplo:

```env
AZURE_OPENAI_ENDPOINT=
AZURE_OPENAI_API_KEY=
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=
AZURE_OPENAI_CHAT_DEPLOYMENT=
```

4. Cambia `get_ai_provider()` para devolver tu proveedor.

El resto del backend no necesita cambios porque RAG, upload y query dependen de la interfaz `AIProvider`.

## Cambiar Tesseract por Azure Document Intelligence

1. Implementa `AzureDocumentIntelligenceOCRProvider` en `backend/app/loaders.py`.
2. Lee endpoint y clave desde variables de entorno:

```env
AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT=
AZURE_DOCUMENT_INTELLIGENCE_KEY=
```

3. Inyecta esa clase en `DocumentLoader`.

Para documentos completos, conviene agregar un metodo especializado de Azure Document Intelligence que procese PDF e imagenes directamente, manteniendo como contrato de salida una lista de partes:

```python
[{"text": "...", "page": 1}]
```

## Errores comunes

### `GOOGLE_API_KEY is required for Gemini`

Falta configurar `.env` o el contenedor no fue recreado luego de editarlo.

```bash
docker compose up --build
```

### Tesseract no reconoce bien el idioma

El Dockerfile instala `tesseract-ocr-spa`. Si necesitas otro idioma, agrega el paquete correspondiente y configura `pytesseract.image_to_string(image, lang="spa")` o el idioma requerido.

### Chroma no responde

Verifica servicios:

```bash
docker compose ps
docker compose logs chroma
```

### Redis no guarda historial

Verifica conectividad desde backend:

```bash
docker compose logs redis
docker compose logs backend
```

### Streamlit no conecta al backend

Dentro de Docker, Streamlit usa `BACKEND_URL=http://backend:9000`. Desde el navegador usa http://localhost:8501.

## Desarrollo local en VS Code

Abre la carpeta `rag-gemini-chroma` en VS Code:

```bash
code rag-gemini-chroma
```

Flujo recomendado:

```bash
docker compose up --build
```

Luego edita archivos en `backend/app` o `frontend`. Para cambios de dependencias, reconstruye:

```bash
docker compose build
docker compose up
```
