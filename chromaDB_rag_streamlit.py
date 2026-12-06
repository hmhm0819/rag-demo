
import os
from pathlib import Path

import streamlit as st
import torch
import chromadb
from transformers import AutoTokenizer, AutoModel
from dotenv import load_dotenv
from openai import OpenAI


# =========================
# 0) 설정
# =========================
load_dotenv()

EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"
PERSIST_DIR = str(Path(__file__).parent / "mychroma")
COLLECTION_NAME = "HYWU-RuleDocuments"
TOP_K = 3
LLM_MODEL = "gpt-5.5"

SYSTEM_PROMPT = (
    "한양여자대학교의 학칙 규정에 대한 내용입니다. "
    "질문과 관련되어 제공된 아래 내용을 참고해서 답변해 주세요. "
    "제공된 자료에 없는 내용은 추측하지 말고 "
    "확인할 수 없다고 답변해 주세요."
)

st.set_page_config(
    page_title="한양여자대학교 학칙 RAG 챗봇",
    page_icon="🎓",
    layout="wide"
)


# =========================
# 1) 임베딩 모델 로드
# =========================
@st.cache_resource
def load_embedding_model():
    tokenizer = AutoTokenizer.from_pretrained(
        EMBED_MODEL_NAME
    )

    embed_model = AutoModel.from_pretrained(
        EMBED_MODEL_NAME
    )

    embed_model.eval()

    return tokenizer, embed_model


tokenizer, embed_model = load_embedding_model()


def embed_text(text: str) -> list[float]:
    with torch.no_grad():
        tokens = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512
        )

        outputs = embed_model(**tokens)

        vec = outputs.last_hidden_state.mean(
            dim=1
        ).squeeze()

    return vec.tolist()


# =========================
# 2) ChromaDB 로드
# =========================
@st.cache_resource
def load_collection():
    chroma_client = chromadb.PersistentClient(
        path=PERSIST_DIR
    )

    return chroma_client.get_collection(
        name=COLLECTION_NAME
    )


collection = load_collection()


# =========================
# 3) Retriever 함수
# =========================
def retrieve(question: str, k: int = TOP_K):

    result = collection.query(
        query_embeddings=[embed_text(question)],
        n_results=k,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    docs = []

    for doc_id, text, meta, dist in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0]
    ):
        docs.append({
            "id": doc_id,
            "content": text,
            "metadata": meta,
            "distance": dist
        })

    return docs


# =========================
# 4) OpenAI 클라이언트
# =========================
def get_setting(key, default=None):
    try:
        return st.secrets.get(
            key, os.getenv(key, default)
        )
    except FileNotFoundError:
        return os.getenv(key, default)


api_key = get_setting("OPENAI_API_KEY")

base_url = get_setting(
    "OPENAI_BASE_URL",
    "https://factchat-cloud.mindlogic.ai/v1/gateway"
)

if not api_key:
    st.error("API 키를 설정해 주세요.")
    st.stop()

client = OpenAI(
    api_key=api_key,
    base_url=base_url
)


# =========================
# 5) RAG 실행 함수
# =========================
def rag_chain(question: str):

    docs = retrieve(question)

    context = "\n".join(
        d["content"] for d in docs
    )

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": (
                f"Question: {question}\n"
                f"Context:\n{context}\n"
                "Answer:"
            )
        }
    ]

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0
    )

    answer = response.choices[0].message.content

    return answer, docs


# =========================
# 6) Streamlit 웹 UI
# =========================
st.title("🎓 한양여자대학교 학칙 RAG 챗봇")

st.markdown(
    "한양여자대학교 학칙 및 규정에 대해 "
    "궁금한 내용을 질문해 주세요."
)

st.caption(
    "등록된 규정 자료를 기반으로 답변합니다."
)

st.divider()


# 사이드바
with st.sidebar:

    st.header("📚 서비스 정보")

    st.success("ChromaDB 연결 완료")

    st.metric(
        "저장된 문서 데이터 수",
        collection.count()
    )

    st.write("임베딩 모델")
    st.code(EMBED_MODEL_NAME)

    st.write("LLM 모델")
    st.code(LLM_MODEL)

    st.write(f"검색 문서 수: {TOP_K}개")

    st.divider()

    if st.button(
        "🗑️ 대화 내역 초기화",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.rerun()


# 대화 내역 초기화
if "messages" not in st.session_state:
    st.session_state.messages = []


# 참고 문서 표시
def show_documents(docs):

    with st.expander("📄 참고한 규정 및 검색 결과"):

        for i, doc in enumerate(docs, 1):

            st.markdown(f"**검색 문서 {i}**")

            st.write(doc["content"])

            st.caption(
                f"거리: {doc['distance']:.4f}"
            )

            if doc["metadata"]:
                st.json(doc["metadata"])

            st.divider()


# 기존 대화 출력
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if "docs" in message:
            show_documents(message["docs"])


# 질문 입력
question = st.chat_input(
    "학칙에 대해 궁금한 내용을 입력하세요."
)


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "관련 규정을 검색하고 있습니다..."
            ):
                answer, docs = rag_chain(question)

            st.markdown(answer)

            show_documents(docs)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "docs": docs
            })

        except Exception as e:

            st.error(
                "답변 생성 중 오류가 발생했습니다."
            )

            st.write(type(e).__name__)
