import json
from functools import partial
from typing import Literal

from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from .config import MODEL
from .prompts import CONTEXT_PROMPT, ANSWER_PROMPT
from .retriever import retrieve


def conversation_state(history):
    """Mantém até três turnos consecutivos com fontes em comum."""
    recent = []
    shared = None
    for _, answer, sources, hits, query, _ in reversed(history):
        if query is None:
            continue
        documents = {hits[i - 1]["source"] for i in sources}
        shared = documents if shared is None else shared & documents
        if not shared and recent:
            break
        turn = {"pergunta": query, "documentos": sorted(documents)}
        if sources:
            turn["resposta"] = answer
        recent.append(turn)
        if len(recent) == 3:
            break
    return recent[::-1]


class Answer(BaseModel):
    resposta: str
    fontes: list[int]


class Intent(BaseModel):
    tipo: Literal["independente", "continuacao", "novo_assunto", "esclarecer"]
    consulta: str


def build_assistant(encoder, collection):
    llm = ChatOpenAI(model=MODEL, temperature=0, timeout=40, max_retries=1)
    return partial(
        ask, encoder=encoder, collection=collection,
        resolver=CONTEXT_PROMPT | llm.with_structured_output(Intent),
        chain=ANSWER_PROMPT | llm.with_structured_output(Answer),
    )


def resolve_query(question, previous, resolver):
    if not previous:
        return question, None

    intent = resolver.invoke({
        "conversation": json.dumps(
            {"contexto_ativo": previous[-1], "apoio": previous[:-1], "atual": question}, ensure_ascii=False
        )
    })
    query = intent.consulta.strip()
    if intent.tipo == "independente":
        return question, None
    if intent.tipo == "novo_assunto":
        return query or question, None
    if intent.tipo == "continuacao":
        return query or question, previous[-1]
    # Uma única fonte ativa permite consultar o documento antes de pedir
    # esclarecimento. A geração ainda deve conferir o sentido da pergunta.
    if len(previous[-1]["documentos"]) == 1:
        return question, previous[-1]
    return None, None


def ask(question, previous=None, *, encoder, collection, resolver, chain):
    query, anchor = resolve_query(question, previous, resolver)
    if not query:
        return "Pode reformular a pergunta indicando o assunto?", [], [], None

    documents = anchor["documentos"] if anchor else []
    hits = retrieve(query, encoder, collection, documents)
    if not hits:
        return "Não encontrei trechos para essa consulta.", [], [], query
    context = {i: hit["text"] for i, hit in enumerate(hits, 1)}
    result = chain.invoke({
        "original": question,
        "question": query,
        "prior": anchor["pergunta"] if anchor else "",
        "context": json.dumps(context, ensure_ascii=False),
    })

    # Os IDs apontam apenas para trechos recuperados nesta consulta.
    sources = list(dict.fromkeys(result.fontes))
    if not result.resposta.strip() or not sources or not set(sources).issubset(context):
        return "Não encontrei essa informação nos documentos disponíveis.", [], [], query
    return result.resposta.strip(), sources, hits, query
