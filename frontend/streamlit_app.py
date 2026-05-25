import os
import uuid

import pandas as pd
import requests
import streamlit as st


API_URL = os.getenv("BACKEND_URL", "http://backend:9000")


def api_get(path: str, **params):
    response = requests.get(f"{API_URL}{path}", params=params, timeout=60)
    response.raise_for_status()
    return response.json()


def api_delete(path: str):
    response = requests.delete(f"{API_URL}{path}", timeout=60)
    response.raise_for_status()
    return response.json()


st.set_page_config(page_title="RAG Gemini Chroma", layout="wide")
st.title("RAG local con Gemini, Chroma y Redis")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

tab_upload, tab_documents, tab_chunks, tab_chat = st.tabs(
    ["Cargar documentos", "Documentos cargados", "Revisar chunks", "Chat RAG"]
)

with tab_upload:
    files = st.file_uploader(
        "Archivos",
        accept_multiple_files=True,
        type=["pdf", "png", "jpg", "jpeg", "txt", "docx"],
    )
    if st.button("Procesar", type="primary", disabled=not files):
        multipart = [("files", (file.name, file.getvalue(), file.type)) for file in files]
        with st.status("Procesando documentos", expanded=True) as status:
            st.write("Extrayendo texto, generando chunks y calculando embeddings...")
            response = requests.post(f"{API_URL}/upload", files=multipart, timeout=600)
            if response.ok:
                results = response.json()["results"]
                st.dataframe(pd.DataFrame(results), use_container_width=True)
                status.update(label="Procesamiento completado", state="complete")
            else:
                status.update(label="Error en procesamiento", state="error")
                st.error(response.text)

with tab_documents:
    if st.button("Actualizar documentos"):
        st.rerun()
    try:
        docs = api_get("/documents")
        if docs:
            st.dataframe(pd.DataFrame(docs), use_container_width=True, hide_index=True)
        else:
            st.info("Todavia no hay documentos procesados.")
    except requests.RequestException as exc:
        st.error(f"No se pudo conectar con el backend: {exc}")

with tab_chunks:
    try:
        docs = api_get("/documents")
        options = {"Todos": None}
        options.update({f"{d['filename']} ({d['chunks']} chunks)": d["document_id"] for d in docs})
        selected = st.selectbox("Documento", list(options.keys()))
        chunks = api_get("/chunks", document_id=options[selected]) if options[selected] else api_get("/chunks")
        if chunks:
            rows = [
                {
                    "id": c["id"],
                    "documento": c["metadata"].get("filename"),
                    "pagina": c["metadata"].get("page"),
                    "chunk": c["metadata"].get("chunk_number"),
                    "caracteres": len(c["text"]),
                }
                for c in chunks
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            for chunk in chunks:
                title = (
                    f"{chunk['metadata'].get('filename')} | "
                    f"chunk {chunk['metadata'].get('chunk_number')} | "
                    f"pagina {chunk['metadata'].get('page')}"
                )
                with st.expander(title):
                    st.write(chunk["text"])
                    st.json(chunk["metadata"])
        else:
            st.info("No hay chunks para mostrar.")
    except requests.RequestException as exc:
        st.error(f"No se pudo cargar chunks: {exc}")

with tab_chat:
    col_session, col_topk = st.columns([3, 1])
    with col_session:
        session_id = st.text_input("session_id", value=st.session_state.session_id)
        st.session_state.session_id = session_id
    with col_topk:
        top_k = st.number_input("top_k", min_value=1, max_value=20, value=4, step=1)

    question = st.text_area("Pregunta", height=100)
    col_ask, col_clear = st.columns([1, 1])
    with col_ask:
        ask = st.button("Preguntar", type="primary", disabled=not question.strip())
    with col_clear:
        clear = st.button("Limpiar memoria")

    if clear:
        try:
            api_delete(f"/memory/{session_id}")
            st.success("Memoria limpiada.")
        except requests.RequestException as exc:
            st.error(f"No se pudo limpiar memoria: {exc}")

    if ask:
        payload = {"question": question, "session_id": session_id, "top_k": int(top_k)}
        with st.spinner("Consultando documentos..."):
            response = requests.post(f"{API_URL}/query", json=payload, timeout=300)
        if response.ok:
            data = response.json()
            st.subheader("Respuesta")
            st.write(data["answer"])

            st.subheader("Fuentes usadas")
            st.dataframe(pd.DataFrame(data["sources"]), use_container_width=True, hide_index=True)

            st.subheader("Chunks recuperados")
            for chunk in data["chunks_used"]:
                metadata = chunk["metadata"]
                with st.expander(
                    f"{metadata.get('filename')} | chunk {metadata.get('chunk_number')} | distancia {chunk.get('distance')}"
                ):
                    st.write(chunk["text"])
                    st.json(metadata)
        else:
            try:
                error_data = response.json()
            except ValueError:
                error_data = {"error": "request_failed", "detail": response.text, "step": "unknown"}
            st.error(error_data.get("error", "request_failed"))
            st.write(f"Step: {error_data.get('step', 'unknown')}")
            st.write(f"Detail: {error_data.get('detail', response.text)}")
