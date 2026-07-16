import streamlit as st
import os
from google import genai
from google.genai import types
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

# Cargamos el archivo .env privado
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

st.set_page_config(page_title="Asistente Legal Docente - Honduras", page_icon="🇭🇳")
st.title("🤖 Asistente Virtual para Docentes de Honduras")
st.subheader("Consulta el Estatuto del Docente y la Ley Fundamental de Educación")

if not api_key:
    st.error("🔑 Error: No se encontró la clave de API.")
    st.stop()

client = genai.Client(api_key=api_key)

@st.cache_resource
def inicializar_base_conocimiento():
    ruta_docs = os.path.abspath("documentos")
    if not os.path.exists(ruta_docs):
        os.makedirs(ruta_docs)
        return None
    
    loader = PyPDFDirectoryLoader(ruta_docs + "/")
    docs = loader.load()
    
    if not docs:
        return None
        
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(docs)
    
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store

vector_db = inicializar_base_conocimiento()

if vector_db is None:
    st.info("📂 Por favor, coloca los documentos PDF dentro de la carpeta 'documentos' para iniciar.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if pregunta := st.chat_input("Escribe tu duda legal o laboral aquí..."):
    with st.chat_message("user"):
        st.markdown(pregunta)
    st.session_state.messages.append({"role": "user", "content": pregunta})
    
    documentos_relacionados = vector_db.similarity_search(pregunta, k=4)
    contexto = "\n\n".join([doc.page_content for doc in documentos_relacionados])
    
    contexto_sistema = (
        "Eres un asesor legal experto en la legislación educativa de Honduras. "
        "Responde de forma clara, empática y rigurosa basándote estrictamente en el contexto proveído. "
        "Si no está, indícalo amablemente.\n\n"
        f"CONTEXTO LEGAL:\n{contexto}"
    )
    
    with st.chat_message("assistant"):
        with st.spinner("Analizando leyes..."):
            try:
                response = client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=pregunta,
                    config=types.GenerateContentConfig(
                        system_instruction=contexto_sistema,
                        temperature=0.2,
                    ),
                )
                respuesta_texto = response.text
                st.markdown(respuesta_texto)
                st.session_state.messages.append({"role": "assistant", "content": respuesta_texto})
            except Exception as e:
                st.error(f"Error: {e}")
