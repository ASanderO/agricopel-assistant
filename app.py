"""Interface Streamlit do assistente documental."""

import logging
import os
import subprocess
import sys
from time import perf_counter

import streamlit as st
from streamlit.runtime import exists

# Permite executar app.py pelo botão Run da IDE e ainda iniciar o Streamlit.
if __name__ == "__main__" and not exists():
    raise SystemExit(subprocess.call([
        sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__),
        "--server.address=localhost",
    ], cwd=os.path.dirname(os.path.abspath(__file__))))

from src.config import MODEL

st.set_page_config(page_title="Agricopel | Assistente")


@st.cache_resource(show_spinner="Inicializando o assistente…")
def prepare():
    """Carrega o modelo E5 e deixa a coleção ChromaDB pronta para consultas.

    O cache evita recarregar o modelo e reabrir o índice a cada pergunta.
    """
    from src.embeddings import Encoder
    from src.vectorstore import fingerprint, sync

    encoder = Encoder()
    collection = sync(fingerprint(), encoder)
    return encoder, collection


@st.cache_resource(show_spinner=False)
def assistant(code_version, resource_id):
    """Cria os prompts e o cliente OpenAI usados pelo fluxo RAG.

    code_version contém horários dos módulos. resource_id identifica os recursos
    carregados. Esses argumentos fazem o cache ser recriado quando o código ou
    o índice muda.
    """
    from src.rag import build_assistant

    return build_assistant(*prepare())


def display(turn):
    """Renderiza pergunta, resposta, fontes e detalhes da recuperação."""
    question, answer, sources, hits, query, elapsed = turn
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        st.write(answer)
        if not hits:
            return
        for i in sources:
            hit = hits[i - 1]
            with st.expander(f"Fonte {i} · {hit['source']} · p. {hit['page']}"):
                st.write(hit["text"])
        with st.expander("Detalhes da busca"):
            st.text(f"Consulta utilizada: {query}")
            st.caption(f"{MODEL} · {elapsed:.1f} s")
            for i, hit in enumerate(hits, 1):
                st.caption(f"{i} · {hit['source']} · p. {hit['page']} · cosseno {hit['score']:.3f}")
                st.write(hit["text"])


# Cada sessão do navegador possui seu próprio histórico.
history = st.session_state.setdefault("chat_history", [])
if history and st.sidebar.button("Limpar conversa"):
    history.clear()
if not os.getenv("OPENAI_API_KEY", "").strip():
    st.info("Preencha OPENAI_API_KEY no arquivo .env e reinicie a aplicação.")
    st.stop()

try:
    # Falhas de inicialização aparecem na interface e ficam registradas no log.
    resources = prepare()
    from src import prompts, rag, retriever
    version = tuple(os.stat(m.__file__).st_mtime_ns for m in (prompts, rag, retriever))
    ask = assistant(version, id(resources))
except Exception:
    logging.exception("Falha ao iniciar o assistente")
    st.error("Não foi possível carregar o modelo ou o índice. Confira o terminal.")
    if st.button("Tentar novamente"):
        st.rerun()
    st.stop()

for turn in history:
    display(turn)

if history:
    question = st.chat_input("Digite sua pergunta", key="chat")
else:
    # Dentro do contêiner, o primeiro campo fica no corpo da página.
    with st.container():
        question = st.chat_input("Digite sua pergunta", key="first_question")

if question and question.strip():
    with st.chat_message("user"):
        st.write(question)
    try:
        with st.spinner("Consultando as fontes…"):
            from src.rag import conversation_state

            start = perf_counter()
            # Prepara somente o contexto recente necessário para a nova pergunta.
            previous = conversation_state(history)
            result = ask(question.strip(), previous)
    except Exception:
        logging.exception("Falha na consulta")
        st.error("Falha na consulta. Confira os PDFs, a conexão e o acesso à API. Veja o terminal para detalhes.")
    else:
        turn = (question, *result, perf_counter() - start)
        history.append(turn)
        st.rerun()

