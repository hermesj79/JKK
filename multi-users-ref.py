import os
import streamlit as st
import tempfile
from datetime import datetime
import logging
import re
import uuid
from typing import Any, List, Dict
from supabase import create_client, Client

# 로깅 설정 (다른 import 전에 설정)
log_dir = "logs"
if not os.path.exists(log_dir):
    os.makedirs(log_dir)

log_filename = os.path.join(log_dir, f"multi_users_chatbot_{datetime.now().strftime('%Y%m%d')}.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename, encoding='utf-8'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# LangChain imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_core.documents import Document

# langchain_perplexity는 조건부 import로 처리 (호환성 문제 해결)
try:
    from langchain_perplexity import ChatPerplexity
    PERPLEXITY_AVAILABLE = True
except (ImportError, AttributeError, ModuleNotFoundError) as e:
    PERPLEXITY_AVAILABLE = False
    ChatPerplexity = None
    logger.warning(f"langchain_perplexity를 import할 수 없습니다 (호환성 문제일 수 있습니다): {e}")
except Exception as e:
    PERPLEXITY_AVAILABLE = False
    ChatPerplexity = None
    logger.warning(f"langchain_perplexity import 중 예상치 못한 오류: {e}")

# HTTP 요청 로그 비활성화
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("langchain").setLevel(logging.WARNING)
logging.getLogger("langchain_openai").setLevel(logging.WARNING)

# Supabase 클라이언트 초기화 (Streamlit Cloud Secrets 지원)
@st.cache_resource
def init_supabase_client() -> Client:
    """Supabase 클라이언트를 초기화합니다."""
    # Streamlit Cloud Secrets 또는 환경변수에서 읽기
    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_ANON_KEY") or os.getenv("SUPABASE_KEY")
    
    if not supabase_url or not supabase_key:
        st.error("SUPABASE_URL과 SUPABASE_ANON_KEY가 환경변수에 설정되어 있지 않습니다.")
        st.info("Streamlit Cloud의 경우: Settings → Secrets에 SUPABASE_URL과 SUPABASE_ANON_KEY를 추가해주세요.")
        st.stop()
    
    return create_client(supabase_url, supabase_key)

supabase_client = init_supabase_client()

# 구분선 및 취소선 제거 함수
def remove_separators(text: str) -> str:
    """답변에서 구분선(---, ===, ___)과 취소선(~~텍스트~~)을 제거합니다."""
    if not text:
        return text
    # 취소선 마크다운 제거 (~~텍스트~~ -> 텍스트)
    text = re.sub(r'~~([^~]+)~~', r'\1', text)
    # 여러 줄에 걸친 구분선 제거 (공백 포함)
    text = re.sub(r'\n\s*-{3,}\s*\n', '\n\n', text)
    text = re.sub(r'\n\s*={3,}\s*\n', '\n\n', text)
    text = re.sub(r'\n\s*_{3,}\s*\n', '\n\n', text)
    # 단독 라인의 구분선 제거
    text = re.sub(r'^\s*-{3,}\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*={3,}\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*_{3,}\s*$', '', text, flags=re.MULTILINE)
    # 연속된 빈 줄 정리 (최대 2개)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

# LLM 모델 선택 함수 (API 키를 session_state에서 가져옴)
def get_llm(model_name: str, temperature: float = 0.7) -> Any:
    """선택된 모델명에 따라 적절한 LLM 인스턴스를 반환합니다."""
    if model_name == "gpt-5.1":
        api_key = st.session_state.get("openai_api_key")
        if not api_key:
            st.error("OpenAI API 키를 입력해주세요.")
            st.stop()
        return ChatOpenAI(model="gpt-5.1", temperature=temperature, streaming=True, api_key=api_key)
    elif model_name == "claude-sonnet-4-5":
        from langchain_anthropic import ChatAnthropic
        api_key = st.session_state.get("anthropic_api_key")
        if not api_key:
            st.error("Anthropic API 키를 입력해주세요.")
            st.stop()
        return ChatAnthropic(model="claude-sonnet-4-5", temperature=temperature, streaming=True, api_key=api_key)
    elif model_name == "gemini-3-pro-preview":
        from langchain_google_genai import ChatGoogleGenerativeAI
        api_key = st.session_state.get("gemini_api_key")
        if not api_key:
            st.error("Gemini API 키를 입력해주세요.")
            st.stop()
        return ChatGoogleGenerativeAI(model="gemini-3-pro-preview", google_api_key=api_key, temperature=temperature, streaming=True)
    else:
        # 기본값: gpt-5.1
        api_key = st.session_state.get("openai_api_key")
        if not api_key:
            st.error("OpenAI API 키를 입력해주세요.")
            st.stop()
        return ChatOpenAI(model="gpt-5.1", temperature=temperature, streaming=True, api_key=api_key)

# 사용자 인증 함수
def sign_up_user(email: str, password: str) -> Dict:
    """사용자 회원가입"""
    try:
        response = supabase_client.auth.sign_up({
            "email": email,
            "password": password
        })
        return {"success": True, "data": response}
    except Exception as e:
        logger.error(f"회원가입 실패: {e}")
        return {"success": False, "error": str(e)}

def sign_in_user(email: str, password: str) -> Dict:
    """사용자 로그인"""
    try:
        response = supabase_client.auth.sign_in_with_password({
            "email": email,
            "password": password
        })
        return {"success": True, "data": response}
    except Exception as e:
        logger.error(f"로그인 실패: {e}")
        return {"success": False, "error": str(e)}

def sign_out_user():
    """사용자 로그아웃"""
    try:
        supabase_client.auth.sign_out()
        return True
    except Exception as e:
        logger.error(f"로그아웃 실패: {e}")
        return False

def get_current_user():
    """현재 로그인한 사용자 정보 가져오기"""
    try:
        user = supabase_client.auth.get_user()
        return user
    except Exception as e:
        logger.error(f"사용자 정보 가져오기 실패: {e}")
        return None

# 세션 제목 자동 생성 함수
def generate_session_title(first_question: str, first_answer: str, llm_model: str) -> str:
    """첫 번째 질문과 답변을 기반으로 세션 제목을 생성합니다."""
    try:
        llm = get_llm(llm_model, temperature=0.7)
        prompt = f"""다음 질문과 답변을 기반으로 간결하고 명확한 세션 제목을 생성해주세요.

질문: {first_question[:200]}

답변: {first_answer[:500]}

요구사항:
- 제목은 최대 30자 이내로 작성
- 질문과 답변의 핵심 내용을 반영
- 한국어로 작성
- 제목만 작성하고 설명이나 추가 텍스트는 포함하지 마세요"""
        
        response = llm.invoke(prompt)
        title = response.content.strip() if hasattr(response, 'content') else str(response).strip()
        # 제목 길이 제한
        if len(title) > 50:
            title = title[:50]
        return title if title else "새 세션"
    except Exception as e:
        logger.error(f"세션 제목 생성 실패: {e}")
        return "새 세션"

# 세션 저장 함수 (user_id 추가)
def save_session_to_supabase(session_id: str, title: str, chat_history: List[Dict], vectorstore=None, user_id: str = None):
    """세션을 Supabase에 저장합니다."""
    try:
        # 1. 세션 정보 저장/업데이트
        session_data = {
            "id": session_id,
            "title": title,
            "updated_at": datetime.now().isoformat()
        }
        
        # user_id가 있으면 추가
        if user_id:
            session_data["user_id"] = user_id
        
        # 세션이 이미 존재하는지 확인
        existing = supabase_client.table("sessions").select("id").eq("id", session_id).execute()
        
        if existing.data:
            # 업데이트
            supabase_client.table("sessions").update(session_data).eq("id", session_id).execute()
        else:
            # 새로 생성
            supabase_client.table("sessions").insert(session_data).execute()
        
        # 2. 채팅 히스토리 저장
        # 기존 채팅 히스토리 삭제 후 재삽입
        supabase_client.table("chat_history").delete().eq("session_id", session_id).execute()
        
        chat_records = []
        for idx, message in enumerate(chat_history):
            chat_records.append({
                "session_id": session_id,
                "role": message["role"],
                "content": message["content"],
                "message_order": idx
            })
        
        if chat_records:
            supabase_client.table("chat_history").insert(chat_records).execute()
        
        logger.info(f"세션 저장 완료: {session_id}")
        return True
    except Exception as e:
        logger.error(f"세션 저장 실패: {e}")
        st.error(f"세션 저장 중 오류가 발생했습니다: {str(e)}")
        return False

# 세션 로드 함수 (user_id 필터링)
def load_session_from_supabase(session_id: str, user_id: str = None):
    """Supabase에서 세션을 로드합니다."""
    try:
        # 1. 세션 정보 확인 (user_id로 필터링)
        session_query = supabase_client.table("sessions").select("*").eq("id", session_id)
        if user_id:
            session_query = session_query.eq("user_id", user_id)
        session_response = session_query.execute()
        
        if not session_response.data:
            st.error("세션을 찾을 수 없거나 접근 권한이 없습니다.")
            return None
        
        session_info = session_response.data[0]
        
        # 2. 채팅 히스토리 로드
        chat_response = supabase_client.table("chat_history").select("*").eq("session_id", session_id).order("message_order").execute()
        
        chat_history = []
        for msg in chat_response.data:
            chat_history.append({
                "role": msg["role"],
                "content": msg["content"]
            })
        
        # 3. Vector store 로드 (세션별로 필터링)
        api_key = st.session_state.get("openai_api_key")
        if not api_key:
            st.error("OpenAI API 키가 필요합니다.")
            return None
        
        embeddings = OpenAIEmbeddings(openai_api_key=api_key)
        vectorstore = SupabaseVectorStore(
            embedding=embeddings,
            client=supabase_client,
            table_name="document_embeddings",
            query_name="match_documents"
        )
        
        # 세션별 문서 필터링을 위한 retriever 설정
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 10, "filter": {"session_id": session_id}}
        )
        
        logger.info(f"세션 로드 완료: {session_id}")
        return {
            "chat_history": chat_history,
            "session_info": session_info,
            "vectorstore": vectorstore,
            "retriever": retriever
        }
    except Exception as e:
        logger.error(f"세션 로드 실패: {e}")
        st.error(f"세션 로드 중 오류가 발생했습니다: {str(e)}")
        return None

# 세션 목록 조회 함수 (user_id 필터링)
def get_all_sessions(user_id: str = None) -> List[Dict]:
    """모든 세션 목록을 조회합니다."""
    try:
        query = supabase_client.table("sessions").select("*")
        if user_id:
            query = query.eq("user_id", user_id)
        response = query.order("updated_at", desc=False).execute()
        # 역순 정렬 (최신순)
        sessions = response.data if response.data else []
        return list(reversed(sessions))
    except Exception as e:
        logger.error(f"세션 목록 조회 실패: {e}")
        return []

# 세션 삭제 함수 (user_id 확인)
def delete_session_from_supabase(session_id: str, user_id: str = None):
    """Supabase에서 세션을 삭제합니다."""
    try:
        # user_id 확인
        if user_id:
            session_check = supabase_client.table("sessions").select("id").eq("id", session_id).eq("user_id", user_id).execute()
            if not session_check.data:
                st.error("세션을 찾을 수 없거나 삭제 권한이 없습니다.")
                return False
        
        # 1. document_embeddings에서 세션 관련 문서 삭제
        supabase_client.table("document_embeddings").delete().eq("metadata->>session_id", session_id).execute()
        
        # 2. chat_history 삭제
        supabase_client.table("chat_history").delete().eq("session_id", session_id).execute()
        
        # 3. file_metadata 삭제
        supabase_client.table("file_metadata").delete().eq("session_id", session_id).execute()
        
        # 4. 세션 삭제
        supabase_client.table("sessions").delete().eq("id", session_id).execute()
        
        logger.info(f"세션 삭제 완료: {session_id}")
        return True
    except Exception as e:
        logger.error(f"세션 삭제 실패: {e}")
        st.error(f"세션 삭제 중 오류가 발생했습니다: {str(e)}")
        return False

# Vector DB에 저장된 파일 목록 조회 (user_id 필터링)
def get_vector_db_files(session_id: str = None, user_id: str = None) -> List[str]:
    """Vector DB에 저장된 파일 목록을 조회합니다."""
    try:
        if session_id:
            # 세션별 파일 목록 조회
            response = supabase_client.table("file_metadata").select("filename").eq("session_id", session_id).execute()
            files = [item["filename"] for item in response.data] if response.data else []
            return list(set(files))  # 중복 제거
        else:
            # 모든 세션의 파일 목록 조회 (user_id 필터링)
            if user_id:
                # user_id로 세션 목록 가져오기
                sessions = get_all_sessions(user_id)
                session_ids = [s["id"] for s in sessions]
                if session_ids:
                    response = supabase_client.table("file_metadata").select("filename").in_("session_id", session_ids).execute()
                else:
                    return []
            else:
                response = supabase_client.table("file_metadata").select("filename").execute()
            files = [item["filename"] for item in response.data] if response.data else []
            return list(set(files))  # 중복 제거
    except Exception as e:
        logger.error(f"파일 목록 조회 실패: {e}")
        return []

# 페이지 설정
st.set_page_config(
    page_title="PDF 기반 멀티유저 멀티세션 RAG 챗봇",
    page_icon="📚",
    layout="wide"
)

# 초기 상태 설정
if "conversation_memory" not in st.session_state:
    st.session_state.conversation_memory = []

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "use_rag" not in st.session_state:
    st.session_state.use_rag = True

if "search_model" not in st.session_state:
    st.session_state.search_model = "사용 안 함"

if "llm_model" not in st.session_state:
    st.session_state.llm_model = "gpt-5.1"

if "current_session_id" not in st.session_state:
    st.session_state.current_session_id = None

if "session_loaded" not in st.session_state:
    st.session_state.session_loaded = False

if "auto_save_enabled" not in st.session_state:
    st.session_state.auto_save_enabled = True

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if "user_id" not in st.session_state:
    st.session_state.user_id = None

if "user_email" not in st.session_state:
    st.session_state.user_email = None

# API 키 초기화
if "openai_api_key" not in st.session_state:
    st.session_state.openai_api_key = ""

if "anthropic_api_key" not in st.session_state:
    st.session_state.anthropic_api_key = ""

if "gemini_api_key" not in st.session_state:
    st.session_state.gemini_api_key = ""

# CSS 스타일
st.markdown("""
<style>
/* 헤딩 스타일 */
h1 {
    font-size: 1.4rem !important;
    font-weight: 600 !important;
    color: #ff69b4 !important; /* 분홍색 */
}
h2 {
    font-size: 1.2rem !important;
    font-weight: 600 !important;
    color: #ffd700 !important; /* 노랑색 */
}
h3 {
    font-size: 1.1rem !important;
    font-weight: 600 !important;
    color: #1f77b4 !important; /* 청색 */
}
h4 {
    font-size: 1.1rem !important;
    font-weight: 600 !important;
}
h5 {
    font-size: 1rem !important;
    font-weight: 600 !important;
}
h6 {
    font-size: 0.95rem !important;
    font-weight: 600 !important;
}

/* 채팅 메시지 스타일 */
.stChatMessage {
    font-size: 0.95rem !important;
    line-height: 1.5 !important;
}

/* 답변 내용 스타일 */
.stChatMessage p {
    font-size: 0.95rem !important;
    line-height: 1.5 !important;
    margin: 0.5rem 0 !important;
}

/* 리스트 스타일 */
.stChatMessage ul, .stChatMessage ol {
    font-size: 0.95rem !important;
    line-height: 1.5 !important;
    margin: 0.5rem 0 !important;
}

.stChatMessage li {
    font-size: 0.95rem !important;
    line-height: 1.5 !important;
    margin: 0.3rem 0 !important;
}

/* 강조 텍스트 스타일 */
.stChatMessage strong, .stChatMessage b {
    font-size: 0.95rem !important;
    font-weight: 600 !important;
}

/* 인용문 스타일 */
.stChatMessage blockquote {
    font-size: 0.95rem !important;
    line-height: 1.5 !important;
    margin: 0.5rem 0 !important;
    padding-left: 1rem !important;
    border-left: 3px solid #e0e0e0 !important;
}

/* 코드 스타일 */
.stChatMessage code {
    font-size: 0.9rem !important;
    background-color: #f5f5f5 !important;
    padding: 0.2rem 0.4rem !important;
    border-radius: 3px !important;
}

/* 전체 텍스트 일관성 */
.stChatMessage * {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
}

/* 버튼 스타일 */
.stButton > button {
    background-color: #ff69b4 !important;
    color: white !important;
    border: none !important;
    border-radius: 5px !important;
    padding: 0.5rem 1rem !important;
    font-weight: bold !important;
}

.stButton > button:hover {
    background-color: #ff1493 !important;
}
</style>
""", unsafe_allow_html=True)

# 제목 영역 (상단에 배치)
st.markdown("""
<div style="margin-top: -3rem; margin-bottom: 1rem;">
""", unsafe_allow_html=True)

col_title, col_empty = st.columns([4, 1])

with col_title:
    # 제목 (더 크게)
    st.markdown("""
    <div style="text-align: center; margin-top: 0.5rem; margin-bottom: 0.5rem;">
        <h1 style="font-size: 7rem; font-weight: bold; margin: 0; line-height: 1.2;">
            <span style="color: #1f77b4;">PDF 기반 멀티유저 멀티세션</span> 
            <span style="color: #ffd700;">RAG 챗봇</span>
        </h1>
    </div>
    """, unsafe_allow_html=True)

with col_empty:
    # 오른쪽 여백
    st.empty()

st.markdown("</div>", unsafe_allow_html=True)

st.markdown("모델을 선택하고 인터넷검색과 RAG 선택해주세요.")

# Perplexity 검색 함수
def search_with_perplexity_chat(prompt: str, history: list, temperature: float = 0.7) -> str:
    if not PERPLEXITY_AVAILABLE:
        return "Perplexity 검색을 사용할 수 없습니다. langchain-perplexity 패키지가 설치되지 않았거나 호환성 문제가 있습니다."
    
    api_key = os.getenv("PERPLEXITY_API_KEY")
    if not api_key:
        return "PERPLEXITY_API_KEY가 환경변수에 설정되어 있지 않습니다."
    
    messages = []
    system_content = """당신은 전문적인 AI 어시스턴트입니다. 답변을 전문적으로 해줘.

답변 형식:
- 답변은 반드시 제목과 본문으로 구분하여 작성하세요
- 제목(# H1)은 질문의 핵심을 짧고 명확하게 요약한 한 문장으로 작성하세요 (최대 20자 이내 권장)
- 제목 다음에 빈 줄을 하나 두고 본문을 작성하세요
- 본문은 ## (H2)와 ### (H3) 헤딩을 사용하여 구조화하세요
- 본문은 서술형으로 작성하되 존대말을 사용하세요
- 개조식이나 불완전한 문장을 사용하지 말고, 완전한 문장으로 서술하세요

주의사항:
- 답변 중간에 구분선(---, ===, ___)을 사용하지 마세요
- 마크다운 구분선이나 선을 그리는 기호를 절대 사용하지 마세요
- 취소선(~~텍스트~~)을 사용하지 마세요. 삭제된 내용을 표시하지 마세요
- 수정된 내용을 표시할 때 취소선이나 선을 그어서 표시하지 마세요"""
    messages.append({"role": "system", "content": system_content})

    filtered_history = []
    last_role = "system"
    for msg in history:
        if msg["role"] not in ["user", "assistant"]:
            continue
        if last_role == "system" and msg["role"] != "user":
            continue
        if last_role == msg["role"]:
            continue
        filtered_history.append(msg)
        last_role = msg["role"]

    messages.extend(filtered_history)

    if not filtered_history or filtered_history[-1]["role"] == "assistant":
        messages.append({"role": "user", "content": prompt})

    if not PERPLEXITY_AVAILABLE:
        return "Perplexity 검색을 사용할 수 없습니다. langchain-perplexity 패키지가 설치되지 않았거나 호환성 문제가 있습니다."
    
    llm = ChatPerplexity(model="sonar-pro", temperature=temperature, api_key=api_key)
    try:
        response = llm.invoke(messages)
        if isinstance(response, str):
            return response
        elif hasattr(response, 'content'):
            return response.content
        else:
            return str(response)
    except Exception as e:
        return f"Perplexity 검색 중 오류: {e}"

# 사이드바 설정
with st.sidebar:
    # 로그인/회원가입 섹션
    if not st.session_state.authenticated:
        st.markdown('<h2 style="color: #ff69b4;">로그인 / 회원가입</h2>', unsafe_allow_html=True)
        
        tab1, tab2 = st.tabs(["로그인", "회원가입"])
        
        with tab1:
            login_email = st.text_input("이메일", key="login_email")
            login_password = st.text_input("비밀번호", type="password", key="login_password")
            
            if st.button("로그인", key="login_btn"):
                if login_email and login_password:
                    result = sign_in_user(login_email, login_password)
                    if result["success"]:
                        st.session_state.authenticated = True
                        st.session_state.user_id = result["data"].user.id
                        st.session_state.user_email = result["data"].user.email
                        st.success("로그인 성공!")
                        st.rerun()
                    else:
                        st.error(f"로그인 실패: {result.get('error', '알 수 없는 오류')}")
                else:
                    st.warning("이메일과 비밀번호를 입력해주세요.")
        
        with tab2:
            signup_email = st.text_input("이메일", key="signup_email")
            signup_password = st.text_input("비밀번호", type="password", key="signup_password")
            signup_password_confirm = st.text_input("비밀번호 확인", type="password", key="signup_password_confirm")
            
            if st.button("회원가입", key="signup_btn"):
                if signup_email and signup_password and signup_password_confirm:
                    if signup_password != signup_password_confirm:
                        st.error("비밀번호가 일치하지 않습니다.")
                    else:
                        result = sign_up_user(signup_email, signup_password)
                        if result["success"]:
                            st.success("회원가입 성공! 로그인해주세요.")
                        else:
                            st.error(f"회원가입 실패: {result.get('error', '알 수 없는 오류')}")
                else:
                    st.warning("모든 필드를 입력해주세요.")
    else:
        # 로그인된 사용자 정보 표시
        st.markdown('<h2 style="color: #ff69b4;">사용자 정보</h2>', unsafe_allow_html=True)
        st.write(f"이메일: {st.session_state.user_email}")
        
        if st.button("로그아웃", key="logout_btn"):
            sign_out_user()
            st.session_state.authenticated = False
            st.session_state.user_id = None
            st.session_state.user_email = None
            st.session_state.chat_history = []
            st.session_state.current_session_id = None
            st.session_state.session_loaded = False
            st.session_state.vectorstore = None
            st.session_state.retriever = None
            st.session_state.processed_files = []
            st.rerun()
        
        st.markdown("---")
        
        # API 키 입력 섹션 (상단에 배치)
        st.markdown('<h2 style="color: #1f77b4;">API 키 설정</h2>', unsafe_allow_html=True)
        st.session_state.openai_api_key = st.text_input("OpenAI API Key", type="password", value=st.session_state.openai_api_key, key="openai_key_input")
        st.session_state.anthropic_api_key = st.text_input("Anthropic API Key", type="password", value=st.session_state.anthropic_api_key, key="anthropic_key_input")
        st.session_state.gemini_api_key = st.text_input("Gemini API Key", type="password", value=st.session_state.gemini_api_key, key="gemini_key_input")
        
        st.markdown("---")
        
        # 세션 관리 섹션
        st.markdown('<h2 style="color: #ff69b4;">세션 관리</h2>', unsafe_allow_html=True)
        
        # 세션 목록 조회
        all_sessions = get_all_sessions(st.session_state.user_id)
        session_options = ["새 세션"] + [f"{s['title']} ({s['id'][:8]}...)" for s in all_sessions]
        session_ids = [None] + [s['id'] for s in all_sessions]
        
        # 이전 선택값 추적을 위한 초기화
        if "prev_selected_session_idx" not in st.session_state:
            st.session_state.prev_selected_session_idx = 0
        
        # 현재 선택된 세션 인덱스 찾기
        current_session_idx = 0
        if st.session_state.current_session_id:
            try:
                current_session_idx = session_ids.index(st.session_state.current_session_id)
            except ValueError:
                current_session_idx = 0
        
        selected_session_idx = st.selectbox(
            "세션 선택",
            range(len(session_options)),
            index=current_session_idx,
            format_func=lambda x: session_options[x],
            key="session_selectbox"
        )
        
        # 세션 선택이 변경되었을 때 자동 로드
        if selected_session_idx != st.session_state.prev_selected_session_idx:
            st.session_state.prev_selected_session_idx = selected_session_idx
            if selected_session_idx > 0:  # "새 세션"이 아닌 경우
                selected_session = all_sessions[selected_session_idx - 1]
                session_id = selected_session["id"]
                
                with st.spinner("세션을 로드하는 중..."):
                    session_data = load_session_from_supabase(session_id, st.session_state.user_id)
                    if session_data:
                        st.session_state.chat_history = session_data["chat_history"]
                        st.session_state.vectorstore = session_data["vectorstore"]
                        st.session_state.retriever = session_data["retriever"]
                        st.session_state.current_session_id = session_id
                        st.session_state.session_loaded = True
                        
                        # 처리된 파일 목록 복원
                        if session_data["session_info"]:
                            files_response = supabase_client.table("file_metadata").select("filename").eq("session_id", session_id).execute()
                            if files_response.data:
                                st.session_state.processed_files = [f["filename"] for f in files_response.data]
                        
                        st.success("세션이 자동으로 로드되었습니다!")
                        st.rerun()
            else:
                # "새 세션" 선택 시 초기화
                if st.session_state.current_session_id:
                    st.session_state.current_session_id = None
                    st.session_state.session_loaded = False
                    st.session_state.chat_history = []
                    st.session_state.vectorstore = None
                    st.session_state.retriever = None
                    st.session_state.processed_files = []
                    st.rerun()
        
        # 세션 로드 버튼 (추가 옵션 - 수동 로드 가능)
        if st.button("세션 로드", key="load_session_btn"):
            if selected_session_idx > 0:  # "새 세션"이 아닌 경우
                selected_session = all_sessions[selected_session_idx - 1]
                session_id = selected_session["id"]
                
                with st.spinner("세션을 로드하는 중..."):
                    session_data = load_session_from_supabase(session_id, st.session_state.user_id)
                    if session_data:
                        st.session_state.chat_history = session_data["chat_history"]
                        st.session_state.vectorstore = session_data["vectorstore"]
                        st.session_state.retriever = session_data["retriever"]
                        st.session_state.current_session_id = session_id
                        st.session_state.session_loaded = True
                        
                        # 처리된 파일 목록 복원
                        if session_data["session_info"]:
                            files_response = supabase_client.table("file_metadata").select("filename").eq("session_id", session_id).execute()
                            if files_response.data:
                                st.session_state.processed_files = [f["filename"] for f in files_response.data]
                        
                        st.success("세션이 로드되었습니다!")
                        st.rerun()
            else:
                st.info("세션을 선택해주세요.")
        
        # 세션 저장 버튼
        if st.button("세션 저장", key="save_session_btn"):
            if len(st.session_state.chat_history) >= 2:  # 최소 질문과 답변이 있어야 함
                # 세션 ID 생성 또는 기존 ID 사용
                if not st.session_state.current_session_id:
                    st.session_state.current_session_id = str(uuid.uuid4())
                
                # 첫 번째 질문과 답변으로 제목 생성
                first_question = st.session_state.chat_history[0]["content"] if st.session_state.chat_history[0]["role"] == "user" else ""
                first_answer = st.session_state.chat_history[1]["content"] if len(st.session_state.chat_history) > 1 and st.session_state.chat_history[1]["role"] == "assistant" else ""
                
                if first_question and first_answer:
                    with st.spinner("세션 제목을 생성하는 중..."):
                        title = generate_session_title(first_question, first_answer, st.session_state.llm_model)
                else:
                    title = "새 세션"
                
                with st.spinner("세션을 저장하는 중..."):
                    # 세션 저장
                    save_session_to_supabase(
                        st.session_state.current_session_id,
                        title,
                        st.session_state.chat_history,
                        st.session_state.vectorstore,
                        st.session_state.user_id
                    )
                    st.success(f"세션이 저장되었습니다: {title}")
            else:
                st.warning("저장할 대화 내용이 없습니다. 먼저 대화를 시작해주세요.")
        
        # 세션 삭제 버튼
        if st.button("세션 삭제", key="delete_session_btn"):
            if st.session_state.current_session_id:
                if delete_session_from_supabase(st.session_state.current_session_id, st.session_state.user_id):
                    st.session_state.current_session_id = None
                    st.session_state.session_loaded = False
                    st.success("세션이 삭제되었습니다!")
                    st.rerun()
            else:
                st.warning("삭제할 세션이 없습니다.")
        
        # 화면 초기화 버튼
        if st.button("화면 초기화", key="clear_screen_btn"):
            st.session_state.chat_history = []
            st.session_state.conversation_memory = []
            st.session_state.current_session_id = None
            st.session_state.session_loaded = False
            # vectorstore와 retriever는 유지 (파일은 그대로 두고 대화만 초기화)
            st.rerun()
        
        # Vector DB 파일 목록 보기 버튼
        if st.button("vectordb", key="show_vectordb_btn"):
            files = get_vector_db_files(st.session_state.current_session_id, st.session_state.user_id)
            if files:
                st.markdown("### Vector DB에 저장된 파일 목록")
                for file in files:
                    st.write(f"- {file}")
            else:
                st.info("Vector DB에 저장된 파일이 없습니다.")
        
        st.markdown("---")
        
        # 1. LLM 모델 선택
        st.markdown('<h2 style="color: #1f77b4;">1. LLM 모델 선택</h2>', unsafe_allow_html=True)
        all_models = ["gpt-5.1", "claude-sonnet-4-5", "gemini-3-pro-preview"]
        
        if 'llm_model' not in st.session_state:
            st.session_state.llm_model = all_models[0]
        
        try:
            current_index = all_models.index(st.session_state.llm_model)
        except ValueError:
            current_index = 0
        
        selected_model = st.radio(
            "사용할 언어모델을 선택하세요",
            options=all_models,
            index=current_index,
            key='llm_model_radio'
        )
        st.session_state.llm_model = selected_model

        # 2. 인터넷 검색 선택
        st.markdown('<h2 style="color: #ffd700;">2. 인터넷 검색</h2>', unsafe_allow_html=True)
        if not PERPLEXITY_AVAILABLE:
            st.warning("⚠️ Perplexity 검색을 사용할 수 없습니다. langchain-perplexity 패키지 호환성 문제로 인해 비활성화되었습니다.")
        
        search_options = ["사용 안 함"]
        if PERPLEXITY_AVAILABLE:
            search_options.append("Perplexity 사용")
        
        current_search_index = 0
        if st.session_state.search_model == "Perplexity 사용" and PERPLEXITY_AVAILABLE:
            current_search_index = 1
        elif st.session_state.search_model == "Perplexity 사용" and not PERPLEXITY_AVAILABLE:
            # Perplexity를 사용할 수 없으면 "사용 안 함"으로 변경
            st.session_state.search_model = "사용 안 함"
        
        search_model = st.radio(
            "인터넷 검색을 사용하시겠습니까?",
            search_options,
            index=current_search_index
        )
        st.session_state.search_model = search_model

        # 3. RAG 선택
        st.markdown('<h2 style="color: #ff69b4;">3. RAG (PDF 검색)</h2>', unsafe_allow_html=True)
        use_rag = st.radio(
            "RAG를 사용하시겠습니까?",
            [
                "사용 안 함",
                "RAG 사용"
            ],
            index=0 if not st.session_state.use_rag else 1
        )
        st.session_state.use_rag = (use_rag == "RAG 사용")

        # 4. PDF 파일 업로드
        st.markdown('<h2 style="color: #d62728;">4. PDF 파일 업로드</h2>', unsafe_allow_html=True)
        uploaded_files = st.file_uploader("PDF 파일을 선택하세요", type="pdf", accept_multiple_files=True)
        
        if uploaded_files:
            process_button = st.button("파일 처리하기")
            
            if process_button:
                with st.spinner("PDF 파일을 처리 중입니다..."):
                    try:
                        # 세션 ID 생성 또는 기존 ID 사용
                        if not st.session_state.current_session_id:
                            st.session_state.current_session_id = str(uuid.uuid4())
                        
                        # 임시 파일 생성 및 처리
                        temp_dir = tempfile.TemporaryDirectory()
                        
                        all_docs = []
                        new_files = []
                        
                        # 각 파일 처리
                        for uploaded_file in uploaded_files:
                            # 이미 처리된 파일 스킵
                            if uploaded_file.name in st.session_state.processed_files:
                                continue
                                
                            temp_file_path = os.path.join(temp_dir.name, uploaded_file.name)
                            
                            # 업로드된 파일을 임시 파일로 저장
                            with open(temp_file_path, "wb") as f:
                                f.write(uploaded_file.getbuffer())
                            
                            # PDF 로더 생성 및 문서 로드
                            loader = PyPDFLoader(temp_file_path)
                            documents = loader.load()
                            
                            # 메타데이터에 파일 이름과 세션 ID 추가
                            for doc in documents:
                                if "source" not in doc.metadata:
                                    doc.metadata["source"] = uploaded_file.name
                                doc.metadata["session_id"] = st.session_state.current_session_id
                                doc.metadata["filename"] = uploaded_file.name
                            
                            all_docs.extend(documents)
                            new_files.append(uploaded_file.name)
                    
                        if not all_docs:
                            st.success("모든 파일이 이미 처리되었습니다.")
                        else:
                            # 텍스트 분할
                            text_splitter = RecursiveCharacterTextSplitter(
                                chunk_size=500,
                                chunk_overlap=100,
                                length_function=len
                            )
                            chunks = text_splitter.split_documents(all_docs)
                            
                            # 임베딩 및 벡터 스토어 생성
                            api_key = st.session_state.get("openai_api_key")
                            if not api_key:
                                st.error("OpenAI API 키를 입력해주세요.")
                                st.stop()
                            
                            embeddings = OpenAIEmbeddings(openai_api_key=api_key)
                            
                            # Supabase Vector Store 사용
                            if st.session_state.vectorstore is None:
                                # 새 벡터 스토어 생성
                                vectorstore = SupabaseVectorStore.from_documents(
                                    documents=chunks,
                                    embedding=embeddings,
                                    client=supabase_client,
                                    table_name="document_embeddings",
                                    query_name="match_documents"
                                )
                                st.session_state.vectorstore = vectorstore
                            else:
                                # 기존 벡터 스토어에 추가
                                try:
                                    st.session_state.vectorstore.add_documents(chunks)
                                except Exception as e:
                                    # 벡터 스토어가 None인 경우 새로 생성
                                    logger.warning(f"기존 벡터 스토어에 추가 실패, 새로 생성: {e}")
                                    vectorstore = SupabaseVectorStore.from_documents(
                                        documents=chunks,
                                        embedding=embeddings,
                                        client=supabase_client,
                                        table_name="document_embeddings",
                                        query_name="match_documents"
                                    )
                                    st.session_state.vectorstore = vectorstore
                            
                            # 검색기 생성
                            st.session_state.retriever = st.session_state.vectorstore.as_retriever(
                                search_type="similarity",
                                search_kwargs={"k": 10}
                            )
                            
                            # 처리된 파일 목록 업데이트
                            st.session_state.processed_files.extend(new_files)
                            
                            # 파일 메타데이터 저장
                            for filename in new_files:
                                file_metadata = {
                                    "session_id": st.session_state.current_session_id,
                                    "filename": filename,
                                    "chunk_count": len([c for c in chunks if c.metadata.get("source") == filename])
                                }
                                supabase_client.table("file_metadata").insert(file_metadata).execute()
                            
                            st.success(f"{len(new_files)}개의 파일이 처리되었습니다!")
                            
                            # 자동 저장 (파일 처리 후)
                            if st.session_state.auto_save_enabled and len(st.session_state.chat_history) > 0:
                                title = f"세션 ({datetime.now().strftime('%Y-%m-%d %H:%M')})"
                                save_session_to_supabase(
                                    st.session_state.current_session_id,
                                    title,
                                    st.session_state.chat_history,
                                    st.session_state.vectorstore,
                                    st.session_state.user_id
                                )
                    
                    except Exception as e:
                        st.error(f"파일 처리 중 오류가 발생했습니다: {str(e)}")
                        st.error("파일이 손상되었거나 지원되지 않는 형식일 수 있습니다.")
                        logger.error(f"PDF 파일 처리 오류: {e}")

        # 처리된 파일 목록 표시
        if st.session_state.processed_files:
            st.markdown('<h3 style="color: #ffd700;">처리된 파일 목록</h3>', unsafe_allow_html=True)
            for file in st.session_state.processed_files:
                st.write(f"- {file}")
        
        # 현재 설정 표시
        st.markdown('<h3 style="color: #1f77b4;">현재 설정</h3>', unsafe_allow_html=True)
        st.text(f"모델: {st.session_state.llm_model}")
        st.text(f"인터넷 검색: {st.session_state.search_model}")
        st.text(f"RAG: {'사용' if st.session_state.use_rag else '사용 안 함'}")
        if st.session_state.processed_files:
            st.text(f"처리된 파일: {len(st.session_state.processed_files)}개")
            st.text(f"대화 기록: {len(st.session_state.chat_history)}개")
        if st.session_state.current_session_id:
            st.text(f"세션 ID: {st.session_state.current_session_id[:8]}...")

# 로그인하지 않은 경우 메인 화면 비활성화
if not st.session_state.authenticated:
    st.info("로그인 후 사용할 수 있습니다. 사이드바에서 로그인 또는 회원가입을 진행해주세요.")
    st.stop()

# 대화 내용 표시
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        if isinstance(message["content"], str):
            st.markdown(message["content"])
        else:
            st.write(message["content"])

# 사용자 입력 영역
if prompt := st.chat_input("질문을 입력하세요"):
    # 사용자 메시지 추가
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.write(prompt)
    
    # --- 1순위: 인터넷 검색 모델 처리 ---
    if st.session_state.search_model == "Perplexity 사용":
        with st.spinner("Perplexity 검색 중..."):
            chat_history_for_perplexity = []
            for msg in st.session_state.chat_history[:-1]:
                if msg["role"] in ["user", "assistant"]:
                    chat_history_for_perplexity.append({"role": msg["role"], "content": msg["content"]})

            response_text = ""
            try:
                response_text = search_with_perplexity_chat(prompt, chat_history_for_perplexity)
                if not response_text or not isinstance(response_text, str):
                    response_text = "Perplexity 검색 결과가 없습니다."
                
                # 답변에서 구분선 제거
                response_text = remove_separators(response_text)
                
                # 다음 질문 3개 생성
                try:
                    llm = get_llm(st.session_state.llm_model, temperature=1)
                    next_questions_prompt = f"""
                    질문자가 한 질문: {prompt}
                    
                    생성된 답변:
                    {response_text}
                    
                    위 질문과 답변 내용을 검토하여, 질문자가 다음에 할 수 있는 중요한 3가지 질문을 생성해주세요.
                    
                    요구사항:
                    - 답변 내용을 더 깊이 이해하기 위한 후속 질문
                    - 답변에서 언급된 내용을 구체화하거나 확장하는 질문
                    - 관련된 다른 주제나 관점을 탐색할 수 있는 질문
                    - 각 질문은 완전한 문장으로 작성하되, 간결하고 명확하게 작성
                    - 질문은 번호 없이 순서대로 나열하되, 각 질문은 별도의 줄에 작성
                    
                    형식:
                    질문1
                    질문2
                    질문3
                    
                    참고: 질문만 작성하고, 설명이나 추가 텍스트는 포함하지 마세요.
                    """
                    next_questions_response = llm.invoke(next_questions_prompt)
                    next_questions_content = next_questions_response.content if hasattr(next_questions_response, 'content') else str(next_questions_response)
                    next_questions = [q.strip() for q in next_questions_content.strip().split('\n') if q.strip() and not q.strip().startswith('#')]
                    next_questions = next_questions[:3]
                    
                    if next_questions:
                        response_text += "\n\n"
                        response_text += "### 💡 다음에 물어볼 수 있는 질문들\n\n"
                        for i, question in enumerate(next_questions, 1):
                            response_text += f"{i}. {question}\n\n"
                except Exception as e:
                    logger.warning(f"다음 질문 생성 실패: {e}")

                with st.chat_message("assistant"):
                    st.markdown(response_text)
                st.session_state.chat_history.append({"role": "assistant", "content": response_text})
                
                # 자동 저장
                if st.session_state.auto_save_enabled and st.session_state.current_session_id:
                    if not st.session_state.current_session_id:
                        st.session_state.current_session_id = str(uuid.uuid4())
                    
                    if len(st.session_state.chat_history) == 2:  # 첫 질문-답변 쌍일 때만 제목 생성
                        first_question = prompt
                        first_answer = response_text
                        title = generate_session_title(first_question, first_answer, st.session_state.llm_model)
                    else:
                        title = f"세션 ({datetime.now().strftime('%Y-%m-%d %H:%M')})"
                    save_session_to_supabase(
                        st.session_state.current_session_id,
                        title,
                        st.session_state.chat_history,
                        st.session_state.vectorstore,
                        st.session_state.user_id
                    )

            except Exception as e:
                error_msg = f"Perplexity 검색 중 오류: {e}"
                st.error(error_msg)
                st.session_state.chat_history.append({"role": "assistant", "content": error_msg})
                logger.error(f"Perplexity 검색 오류: {e}")

    # --- 2순위: RAG 또는 직접 LLM 답변 (인터넷 검색 '사용 안 함'일 때만 실행) ---
    elif st.session_state.search_model == "사용 안 함":
        # --- 2-1: RAG 사용이 선택되었고 PDF 파일이 있는 경우 ---
        if st.session_state.use_rag and st.session_state.retriever is not None:
            with st.spinner("PDF 기반 RAG 답변을 생성 중입니다..."):
                try:
                    # RAG 검색 (상위 3개 문서만 사용)
                    retrieved_docs = st.session_state.retriever.invoke(prompt)
                    
                    if not retrieved_docs:
                        response = f"죄송합니다. '{prompt}'에 대한 관련 문서를 찾을 수 없습니다."
                    else:
                        # 상위 3개 문서만 사용
                        top_docs = retrieved_docs[:3]
                        
                        # 컨텍스트 구성
                        context_text = ""
                        max_context_length = 8000
                        current_length = 0
                        
                        for i, doc in enumerate(top_docs):
                            doc_text = f"[문서 {i+1}]\n{doc.page_content}\n\n"
                            if current_length + len(doc_text) > max_context_length:
                                st.warning(f"토큰 제한으로 인해 문서 {i+1}개만 사용합니다.")
                                break
                            context_text += doc_text
                            current_length += len(doc_text)
                        
                        # 과거 대화 맥락 구성
                        conversation_context = ""
                        if st.session_state.conversation_memory:
                            conversation_context = "\n\n=== 이전 대화 맥락 ===\n"
                            # 최근 50개 대화 사용
                            recent_conversations = st.session_state.conversation_memory[-50:]
                            for conv in recent_conversations:
                                conversation_context += f"{conv}\n"
                            conversation_context += "=== 대화 맥락 끝 ===\n"
                        
                        # 시스템 프롬프트 구성
                        system_prompt = f"""
                        질문: {prompt}
                        
                        관련 문서:
                        {context_text}{conversation_context}
                        
                        위 문서 내용과 이전 대화 맥락을 모두 고려하여 질문에 답변해주세요.
                        이전 대화에서 언급된 내용이 있다면 그것을 참조하여 더 정확하고 맥락적인 답변을 제공하세요.
                        
                        답변 형식:
                        - 답변은 반드시 제목과 본문으로 구분하여 작성하세요
                        - 제목(# H1)은 질문의 핵심을 짧고 명확하게 요약한 한 문장으로 작성하세요 (최대 20자 이내 권장)
                        - 제목 다음에 빈 줄을 하나 두고 본문을 작성하세요
                        - 본문은 ## (H2)와 ### (H3) 헤딩을 사용하여 구조화하세요
                        - 본문은 서술형으로 작성하되 존대말을 사용하세요
                        - 개조식이나 불완전한 문장을 사용하지 말고, 완전한 문장으로 서술하세요
                        
                        주의사항:
                        - 답변 중간에 (문서1), (문서2) 같은 참조 표시를 하지 마세요
                        - "참조 문서:", "제공된 문서", "문서 1, 문서 2" 같은 문구를 사용하지 마세요
                        - 답변은 순수한 내용만 포함하고, 참조 관련 문구는 전혀 포함하지 마세요
                        - 답변 끝에 참조 정보나 출처 관련 문구를 추가하지 마세요
                        - 답변 중간에 구분선(---, ===, ___)을 사용하지 마세요
                        - 마크다운 구분선이나 선을 그리는 기호를 절대 사용하지 마세요
                        - 취소선(~~텍스트~~)을 사용하지 마세요. 삭제된 내용을 표시하지 마세요
                        - 수정된 내용을 표시할 때 취소선이나 선을 그어서 표시하지 마세요
                        """
                        
                        # LLM으로 답변 생성 (스트리밍 모드)
                        llm = get_llm(st.session_state.llm_model, temperature=1)
                        
                        response = ""
                        with st.chat_message("assistant"):
                            stream_placeholder = st.empty()
                            # 스트리밍으로 답변 생성
                            for chunk in llm.stream(system_prompt):
                                if hasattr(chunk, 'content'):
                                    chunk_text = chunk.content
                                else:
                                    chunk_text = str(chunk)
                                response += chunk_text
                                # 실시간으로 표시 (구분선 제거 포함)
                                cleaned_response = remove_separators(response)
                                stream_placeholder.markdown(cleaned_response)
                        
                        # 답변에서 구분선 제거
                        response = remove_separators(response)
                    
                        # 다음 질문 3개 생성
                        next_questions_prompt = f"""
                        질문자가 한 질문: {prompt}
                        
                        생성된 답변:
                        {response}
                        
                        위 질문과 답변 내용을 검토하여, 질문자가 다음에 할 수 있는 중요한 3가지 질문을 생성해주세요.
                        
                        요구사항:
                        - 답변 내용을 더 깊이 이해하기 위한 후속 질문
                        - 답변에서 언급된 내용을 구체화하거나 확장하는 질문
                        - 관련된 다른 주제나 관점을 탐색할 수 있는 질문
                        - 각 질문은 완전한 문장으로 작성하되, 간결하고 명확하게 작성
                        - 질문은 번호 없이 순서대로 나열하되, 각 질문은 별도의 줄에 작성
                        
                        형식:
                        질문1
                        질문2
                        질문3
                        
                        참고: 질문만 작성하고, 설명이나 추가 텍스트는 포함하지 마세요.
                        """
                        
                        try:
                            next_questions_response = llm.invoke(next_questions_prompt)
                            next_questions_content = next_questions_response.content if hasattr(next_questions_response, 'content') else str(next_questions_response)
                            # 질문들을 리스트로 파싱
                            next_questions = [q.strip() for q in next_questions_content.strip().split('\n') if q.strip() and not q.strip().startswith('#')]
                            # 최대 3개만 선택
                            next_questions = next_questions[:3]
                            
                            # 답변 끝에 다음 질문 추가
                            if next_questions:
                                response += "\n\n"
                                response += "### 💡 다음에 물어볼 수 있는 질문들\n\n"
                                for i, question in enumerate(next_questions, 1):
                                    response += f"{i}. {question}\n\n"
                                # 다음 질문 추가 후 다시 표시
                                with st.chat_message("assistant"):
                                    st.markdown(response)
                        except Exception as e:
                            # 다음 질문 생성 실패 시 무시하고 원래 답변만 표시
                            logger.warning(f"다음 질문 생성 실패: {e}")
                        
                        # 대화 기록에 추가
                        st.session_state.chat_history.append({"role": "assistant", "content": response})
                        
                        # 대화 맥락 메모리에 추가 (최근 50개 대화 유지)
                        st.session_state.conversation_memory.append(f"사용자: {prompt}")
                        st.session_state.conversation_memory.append(f"AI: {response}")
                        if len(st.session_state.conversation_memory) > 100:  # 50개 대화 = 100개 메시지
                            st.session_state.conversation_memory = st.session_state.conversation_memory[-100:]
                        
                        # 자동 저장
                        if st.session_state.auto_save_enabled:
                            if not st.session_state.current_session_id:
                                st.session_state.current_session_id = str(uuid.uuid4())
                            
                            if len(st.session_state.chat_history) == 2:  # 첫 질문-답변 쌍일 때만 제목 생성
                                first_question = prompt
                                first_answer = response
                                title = generate_session_title(first_question, first_answer, st.session_state.llm_model)
                            else:
                                title = f"세션 ({datetime.now().strftime('%Y-%m-%d %H:%M')})"
                            save_session_to_supabase(
                                st.session_state.current_session_id,
                                title,
                                st.session_state.chat_history,
                                st.session_state.vectorstore,
                                st.session_state.user_id
                            )
                    
                except Exception as e:
                    with st.chat_message("assistant"):
                        st.write(f"오류가 발생했습니다: {str(e)}")
                    st.session_state.chat_history.append({"role": "assistant", "content": f"오류가 발생했습니다: {str(e)}"})
                    logger.error(f"RAG 답변 생성 오류: {e}")

        # --- 2-2: RAG 사용이 선택되지 않았거나 PDF 파일이 없는 경우 (직접 LLM 사용) ---
        else:
            if st.session_state.use_rag and st.session_state.retriever is None:
                with st.chat_message("assistant"):
                    st.warning("RAG를 사용하려면 먼저 PDF 파일을 업로드하고 처리해주세요.")
                st.session_state.chat_history.append({"role": "assistant", "content": "RAG를 사용하려면 먼저 PDF 파일을 업로드하고 처리해주세요."})
                logger.warning("RAG 선택되었으나 PDF 파일이 없음")
            else:
                try:
                    llm = get_llm(st.session_state.llm_model, temperature=1)
                    direct_prompt = f"""당신은 유능한 AI 어시스턴트입니다. 반드시 한국어로 답변해주세요.

질문: {prompt}

답변 형식:
- 답변은 반드시 제목과 본문으로 구분하여 작성하세요
- 제목(# H1)은 질문의 핵심을 짧고 명확하게 요약한 한 문장으로 작성하세요 (최대 20자 이내 권장)
- 제목 다음에 빈 줄을 하나 두고 본문을 작성하세요
- 본문은 ## (H2)와 ### (H3) 헤딩을 사용하여 구조화하세요
- 본문은 서술형으로 작성하되 존대말을 사용하세요
- 개조식이나 불완전한 문장을 사용하지 말고, 완전한 문장으로 서술하세요

주의사항:
- 답변 중간에 구분선(---, ===, ___)을 사용하지 마세요
- 마크다운 구분선이나 선을 그리는 기호를 절대 사용하지 마세요
- 취소선(~~텍스트~~)을 사용하지 마세요. 삭제된 내용을 표시하지 마세요
- 수정된 내용을 표시할 때 취소선이나 선을 그어서 표시하지 마세요"""
                    
                    response = ""
                    with st.chat_message("assistant"):
                        stream_placeholder = st.empty()
                        # 스트리밍으로 답변 생성
                        for chunk in llm.stream(direct_prompt):
                            if hasattr(chunk, 'content'):
                                chunk_text = chunk.content
                            else:
                                chunk_text = str(chunk)
                            response += chunk_text
                            # 실시간으로 표시 (구분선 제거 포함)
                            cleaned_response = remove_separators(response)
                            stream_placeholder.markdown(cleaned_response)
                    
                    # 답변에서 구분선 제거
                    response = remove_separators(response)
                    
                    # 다음 질문 3개 생성
                    try:
                        next_questions_prompt = f"""
                        질문자가 한 질문: {prompt}
                        
                        생성된 답변:
                        {response}
                        
                        위 질문과 답변 내용을 검토하여, 질문자가 다음에 할 수 있는 중요한 3가지 질문을 생성해주세요.
                        
                        요구사항:
                        - 답변 내용을 더 깊이 이해하기 위한 후속 질문
                        - 답변에서 언급된 내용을 구체화하거나 확장하는 질문
                        - 관련된 다른 주제나 관점을 탐색할 수 있는 질문
                        - 각 질문은 완전한 문장으로 작성하되, 간결하고 명확하게 작성
                        - 질문은 번호 없이 순서대로 나열하되, 각 질문은 별도의 줄에 작성
                        
                        형식:
                        질문1
                        질문2
                        질문3
                        
                        참고: 질문만 작성하고, 설명이나 추가 텍스트는 포함하지 마세요.
                        """
                        next_questions_response = llm.invoke(next_questions_prompt)
                        next_questions_content = next_questions_response.content if hasattr(next_questions_response, 'content') else str(next_questions_response)
                        next_questions = [q.strip() for q in next_questions_content.strip().split('\n') if q.strip() and not q.strip().startswith('#')]
                        next_questions = next_questions[:3]
                        
                        if next_questions:
                            response += "\n\n"
                            response += "### 💡 다음에 물어볼 수 있는 질문들\n\n"
                            for i, question in enumerate(next_questions, 1):
                                response += f"{i}. {question}\n\n"
                            # 다음 질문 추가 후 다시 표시
                            with st.chat_message("assistant"):
                                st.markdown(response)
                    except Exception as e:
                        logger.warning(f"다음 질문 생성 실패: {e}")
                    
                    st.session_state.chat_history.append({"role": "assistant", "content": response})
                    
                    # 자동 저장
                    if st.session_state.auto_save_enabled:
                        if not st.session_state.current_session_id:
                            st.session_state.current_session_id = str(uuid.uuid4())
                        
                        if len(st.session_state.chat_history) == 2:  # 첫 질문-답변 쌍일 때만 제목 생성
                            first_question = prompt
                            first_answer = response
                            title = generate_session_title(first_question, first_answer, st.session_state.llm_model)
                        else:
                            title = f"세션 ({datetime.now().strftime('%Y-%m-%d %H:%M')})"
                        save_session_to_supabase(
                            st.session_state.current_session_id,
                            title,
                            st.session_state.chat_history,
                            st.session_state.vectorstore,
                            st.session_state.user_id
                        )
                except Exception as e:
                    error_message = f"LLM 생성 중 오류 발생: {e}"
                    st.error(error_message)
                    st.session_state.chat_history.append({"role": "assistant", "content": error_message})
                    logger.error(f"LLM 답변 생성 오류: {e}")
