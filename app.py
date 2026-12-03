import os

import re

import json

from typing import TypedDict

import pandas as pd

import streamlit as st

from databricks import sql

from databricks.sdk.core import Config

from databricks.ai_search.client import AISearchClient

from sentence_transformers import SentenceTransformer

from langgraph.graph import StateGraph, START, END

# ============================================================

# CONFIGURATION

# ============================================================

cfg = Config()

APP_TITLE = "Quality Assistant"

# ------------------------------------------------------------

# AI SEARCH INDEX

# ------------------------------------------------------------

INDEX_NAME = "dev.knowledge.quality_document_search"

# ------------------------------------------------------------

# LLM

# ------------------------------------------------------------

LLM_MODEL = "system.ai.gemma-3-12b"

# ------------------------------------------------------------

# EMBEDDING MODEL

# IMPORTANT:

# This must match the model used to create the indexed

# document embeddings.

# ------------------------------------------------------------

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

EMBEDDING_DIMENSION = 384

# ------------------------------------------------------------

# SEARCH

# ------------------------------------------------------------

DEFAULT_NUM_RESULTS = 5

SEARCH_COLUMNS = [

    "chunk_id",

    "document_id",

    "document_name",

    "document_type",

    "deviation_id",

    "site_id",

    "product_id",

    "batch_id",

    "equipment_id",

    "severity_code",

    "status_code",

    "production_line",

    "page_number",

    "chunk_number",

    "text",

    "source_path"

]

# ------------------------------------------------------------

# GOLD TABLES

# ------------------------------------------------------------

FACT_DEVIATION = "dev.gold.fact_deviation"

FACT_INVESTIGATION = "dev.gold.fact_investigation"

FACT_CAPA = "dev.gold.fact_capa"

FACT_CAPA_ACTION = "dev.gold.fact_capa_action"

# ============================================================

# PAGE CONFIG

# ============================================================

st.set_page_config(

    page_title=APP_TITLE,

    page_icon="🧪",

    layout="wide"

)

# ============================================================

# CUSTOM CSS

# ============================================================

st.markdown(

    """

    <style>

    #MainMenu {

        visibility: hidden;

    }

    footer {

        visibility: hidden;

    }

    header {

        visibility: hidden;

    }

    .block-container {

        max-width: 1150px;

        padding-top: 25px;

        padding-bottom: 100px;

    }

    .app-title {

        font-size: 32px;

        font-weight: 700;

        margin-bottom: 5px;

    }

    .app-subtitle {

        font-size: 15px;

        color: #6b7280;

        margin-bottom: 30px;

    }

    .welcome-container {

        text-align: center;

        padding-top: 70px;

        padding-bottom: 25px;

    }

    .welcome-icon {

        font-size: 55px;

        margin-bottom: 10px;

    }

    .welcome-title {

        font-size: 28px;

        font-weight: 650;

        margin-bottom: 8px;

    }

    .welcome-subtitle {

        color: #6b7280;

        font-size: 15px;

    }

    section[data-testid="stSidebar"] {

        border-right: 1px solid #e5e7eb;

    }

    .sidebar-title {

        font-size: 21px;

        font-weight: 700;

        margin-bottom: 20px;

    }

    .source-page {

        display: inline-block;

        padding: 5px 10px;

        margin: 3px 5px 3px 0;

        border-radius: 15px;

        background-color: #f1f3f5;

        font-size: 12px;

    }

    .gold-source {

        display: inline-block;

        padding: 5px 10px;

        margin: 3px 5px 3px 0;

        border-radius: 15px;

        background-color: #eef6ff;

        font-size: 12px;

    }

    </style>

    """,

    unsafe_allow_html=True

)

# ============================================================

# SESSION STATE

# ============================================================

if "messages" not in st.session_state:

    st.session_state.messages = []

# ============================================================

# SQL CONNECTION

# ============================================================

def get_connection():

    warehouse_id = os.getenv(

        "DATABRICKS_WAREHOUSE_ID"

    )

    if not warehouse_id:

        raise RuntimeError(

            "DATABRICKS_WAREHOUSE_ID is missing. "

            "Configure the SQL Warehouse as an App resource."

        )

    return sql.connect(

        server_hostname=cfg.host,

        http_path=f"/sql/1.0/warehouses/{warehouse_id}",

        credentials_provider=lambda: cfg.authenticate

    )

# ============================================================

# EXECUTE SQL

# ============================================================

def execute_sql(query):

    connection = get_connection()

    try:

        with connection.cursor() as cursor:

            cursor.execute(query)

            if cursor.description is None:

                return pd.DataFrame()

            columns = [

                desc[0]

                for desc in cursor.description

            ]

            rows = cursor.fetchall()

            return pd.DataFrame(

                rows,

                columns=columns

            )

    finally:

        connection.close()

# ============================================================

# AI SEARCH CLIENT

# ============================================================

@st.cache_resource

def get_ai_search_index():

    client_id = os.getenv(

        "DATABRICKS_CLIENT_ID"

    )

    client_secret = os.getenv(

        "DATABRICKS_CLIENT_SECRET"

    )

    if not client_id or not client_secret:

        raise RuntimeError(

            "Databricks App service principal credentials "

            "are not available."

        )

    client = AISearchClient(

        workspace_url=cfg.host,

        service_principal_client_id=client_id,

        service_principal_client_secret=client_secret

    )

    return client.get_index(

        endpoint_name="retail_ai_search_endpoint",

        index_name=INDEX_NAME

    )

# ============================================================

# EMBEDDING MODEL

# ============================================================

@st.cache_resource

def get_embedding_model():

    return SentenceTransformer(

        EMBEDDING_MODEL

    )

embedding_model = get_embedding_model()

# ============================================================

# EXTRACT DEVIATION ID

# ============================================================

def extract_deviation_id(question):

    if not question:

        return None

    pattern = r"DEV-\d{4}-\d+"

    match = re.search(

        pattern,

        question.upper()

    )

    if match:

        return match.group(0)

    return None

# ============================================================

# BUILD SEARCH QUERY

# ============================================================

def build_search_query(question):

    previous_questions = []

    for message in st.session_state.messages:

        if message["role"] == "user":

            previous_questions.append(

                message["content"]

            )

    previous_questions = (

        previous_questions[-2:]

    )

    if not previous_questions:

        return question

    previous_context = "\n".join(

        previous_questions

    )

    return f"""

Previous conversation:

{previous_context}

Current question:

{question}

"""

# ============================================================

# AI SEARCH

# ============================================================

def search_quality_documents(

    question,

    num_results=5

):

    if not question:

        return []

    index = get_ai_search_index()

    # Generate query embedding using the same model used

    # to create the indexed document embeddings.

    query_vector = embedding_model.encode(

        question,

        normalize_embeddings=True

    ).tolist()

    # Verified HYBRID pattern for the self-managed embeddings:

    # pass BOTH query_text and query_vector.

    results = index.similarity_search(

        query_text=question,

        query_vector=query_vector,

        columns=SEARCH_COLUMNS,

        num_results=num_results,

        query_type="HYBRID"

    )

    # Parse Databricks AI Search response.

    column_names = [

        column["name"]

        for column in results["manifest"]["columns"]

    ]

    rows = results["result"]["data_array"]

    documents = [

        dict(zip(column_names, row))

        for row in rows

    ]

    # Prioritize exact deviation matches while retaining

    # semantically similar historical events.

    requested_deviation = extract_deviation_id(question)

    if requested_deviation:

        exact_matches = [

            doc

            for doc in documents

            if str(doc.get("deviation_id", "")).upper()

            == requested_deviation.upper()

        ]

        related_matches = [

            doc

            for doc in documents

            if str(doc.get("deviation_id", "")).upper()

            != requested_deviation.upper()

        ]

        documents = exact_matches + related_matches

    return documents

# ============================================================

# GOLD TABLE COLUMN DISCOVERY

# ============================================================

@st.cache_data(ttl=600)

def get_table_columns(table_name):

    schema_name = table_name.split(".")[1]

    table_name_only = table_name.split(".")[2]

    query = f"""

        SELECT

            column_name

        FROM system.information_schema.columns

        WHERE table_catalog = 'dev'

          AND table_schema = '{schema_name}'

          AND table_name = '{table_name_only}'

        ORDER BY ordinal_position

    """

    try:

        df = execute_sql(query)

        if df.empty:

            return []

        return df["column_name"].tolist()

    except Exception as e:

        print(

            f"Column discovery failed for {table_name}: {e}"

        )

        return []

# ============================================================

# FIND DEVIATION COLUMN

# ============================================================

def find_deviation_column(columns):

    candidates = [

        "deviation_id",

        "deviation_number",

        "deviation_no",

        "event_id",

        "quality_event_id"

    ]

    lower_columns = {

        column.lower(): column

        for column in columns

    }

    for candidate in candidates:

        if candidate.lower() in lower_columns:

            return lower_columns[

                candidate.lower()

            ]

    return None

# ============================================================

# FIND GENERIC ID COLUMN

# ============================================================

def find_id_column(

    columns,

    candidates

):

    lower_columns = {

        column.lower(): column

        for column in columns

    }

    for candidate in candidates:

        if candidate.lower() in lower_columns:

            return lower_columns[

                candidate.lower()

            ]

    return None

# ============================================================

# GOLD — DEVIATION

# ============================================================

def get_gold_deviation(

    deviation_id

):

    if not deviation_id:

        return pd.DataFrame()

    columns = get_table_columns(

        FACT_DEVIATION

    )

    deviation_column = find_deviation_column(

        columns

    )

    if not deviation_column:

        return pd.DataFrame()

    # Safe because deviation_column comes from

    # information_schema, not user input.

    escaped_id = deviation_id.replace(

        "'",

        "''"

    )

    query = f"""

        SELECT *

        FROM {FACT_DEVIATION}

        WHERE {deviation_column} = '{escaped_id}'

        LIMIT 20

    """

    return execute_sql(query)

# ============================================================

# GOLD — INVESTIGATION

# ============================================================

def get_gold_investigation(

    deviation_id

):

    if not deviation_id:

        return pd.DataFrame()

    columns = get_table_columns(

        FACT_INVESTIGATION

    )

    deviation_column = find_deviation_column(

        columns

    )

    if not deviation_column:

        return pd.DataFrame()

    escaped_id = deviation_id.replace(

        "'",

        "''"

    )

    query = f"""

        SELECT *

        FROM {FACT_INVESTIGATION}

        WHERE {deviation_column} = '{escaped_id}'

        LIMIT 50

    """

    return execute_sql(query)

# ============================================================

# GOLD — CAPA

# ============================================================

def get_gold_capa(

    deviation_id

):

    if not deviation_id:

        return pd.DataFrame()

    columns = get_table_columns(

        FACT_CAPA

    )

    deviation_column = find_deviation_column(

        columns

    )

    if not deviation_column:

        return pd.DataFrame()

    escaped_id = deviation_id.replace(

        "'",

        "''"

    )

    query = f"""

        SELECT *

        FROM {FACT_CAPA}

        WHERE {deviation_column} = '{escaped_id}'

        LIMIT 50

    """

    return execute_sql(query)

# ============================================================

# GOLD — CAPA ACTION

# ============================================================

def get_gold_capa_action(

    deviation_id

):

    if not deviation_id:

        return pd.DataFrame()

    columns = get_table_columns(

        FACT_CAPA_ACTION

    )

    deviation_column = find_deviation_column(

        columns

    )

    if not deviation_column:

        return pd.DataFrame()

    escaped_id = deviation_id.replace(

        "'",

        "''"

    )

    query = f"""

        SELECT *

        FROM {FACT_CAPA_ACTION}

        WHERE {deviation_column} = '{escaped_id}'

        LIMIT 100

    """

    return execute_sql(query)

# ============================================================

# GOLD RETRIEVAL

# ============================================================

def retrieve_gold_data(

    deviation_id

):

    results = {}

    if not deviation_id:

        return results

    tables = {

        "Deviation": get_gold_deviation,

        "Investigation": get_gold_investigation,

        "CAPA": get_gold_capa,

        "CAPA Action": get_gold_capa_action

    }

    for name, function in tables.items():

        try:

            df = function(

                deviation_id

            )

            if not df.empty:

                results[name] = df

        except Exception as e:

            print(

                f"Gold retrieval failed for {name}: {e}"

            )

    return results

# ============================================================

# DATAFRAME → TEXT

# ============================================================

def dataframe_to_context(

    df,

    title

):

    if df is None or df.empty:

        return (

            f"\n===== {title} =====\n"

            "No records found."

        )

    context = [

        f"\n===== {title} ====="

    ]

    for _, row in df.iterrows():

        values = []

        for column in df.columns:

            value = row[column]

            if pd.notna(value):

                values.append(

                    f"{column}: {value}"

                )

        if values:

            context.append(

                " | ".join(values)

            )

    return "\n".join(context)

# ============================================================

# GOLD → CONTEXT

# ============================================================

def gold_to_context(

    gold_results

):

    if not gold_results:

        return (

            "NO STRUCTURED GOLD DATA WAS RETRIEVED."

        )

    context = []

    for table_name, df in gold_results.items():

        context.append(

            dataframe_to_context(

                df,

                table_name

            )

        )

    return "\n".join(context)

# ============================================================

# DOCUMENT → CONTEXT

# ============================================================

def documents_to_context(

    documents

):

    if not documents:

        return (

            "NO DOCUMENT EVIDENCE WAS RETRIEVED."

        )

    context = []

    for i, doc in enumerate(

        documents,

        start=1

    ):

        context.append(

            f"""

==================================================

DOCUMENT SOURCE {i}

==================================================

DOCUMENT:

{doc.get("document_name", "")}

DOCUMENT TYPE:

{doc.get("document_type", "")}

DEVIATION:

{doc.get("deviation_id", "")}

SITE:

{doc.get("site_id", "")}

PRODUCT:

{doc.get("product_id", "")}

BATCH:

{doc.get("batch_id", "")}

EQUIPMENT:

{doc.get("equipment_id", "")}

SEVERITY:

{doc.get("severity_code", "")}

STATUS:

{doc.get("status_code", "")}

PRODUCTION LINE:

{doc.get("production_line", "")}

PAGE:

{doc.get("page_number", "")}

CHUNK:

{doc.get("chunk_number", "")}

SEARCH SCORE:

{doc.get("score", "")}

CONTENT:

{doc.get("text", "")}

"""

        )

    return "\n".join(context)

# ============================================================

# CONVERSATION CONTEXT

# ============================================================

def conversation_to_context():

    if not st.session_state.messages:

        return "No previous conversation."

    history = []

    recent_messages = (

        st.session_state.messages[-6:]

    )

    for message in recent_messages:

        role = message["role"]

        content = message["content"]

        history.append(

            f"{role.upper()}: {content}"

        )

    return "\n".join(history)

# ============================================================

# GEMMA ANSWER GENERATION

# ============================================================

def generate_answer(

    question,

    gold_context,

    document_context

):

    conversation_context = (

        conversation_to_context()

    )

    # --------------------------------------------------------

    # Escape SQL strings

    # --------------------------------------------------------

    question_sql = question.replace(

        "'",

        "''"

    )

    gold_context_sql = gold_context.replace(

        "'",

        "''"

    )

    document_context_sql = document_context.replace(

        "'",

        "''"

    )

    conversation_context_sql = (

        conversation_context.replace(

            "'",

            "''"

        )

    )

    # --------------------------------------------------------

    # Prompt

    # --------------------------------------------------------

    prompt = f"""

You are a Quality Assistant for a pharmaceutical

quality organization.

Your job is to answer the user's question using ONLY

the supplied structured Gold data and document evidence.

==================================================

STRICT KNOWLEDGE RULES

==================================================

1. Use ONLY the supplied Quality data.

2. Do NOT use outside knowledge.

3. Do NOT invent facts.

4. Do NOT guess.

5. Do NOT make unsupported assumptions.

6. If the supplied evidence does not contain enough

   information, say:

"I could not find sufficient information in the

available Quality data and documents."

7. Structured Gold data is authoritative for:

   - deviation status

   - severity

   - site

   - product

   - batch

   - investigation records

   - CAPA records

   - CAPA actions

   - dates

   - owners

   - other structured fields

8. Document evidence is authoritative for:

   - detailed descriptions

   - investigation narrative

   - findings

   - root cause statements

   - containment

   - evidence

   - supporting narrative

9. When document evidence supports an answer,

   mention the document name and page number.

10. Never create a root cause that is not explicitly

    supported by the supplied evidence.

11. Never claim that a CAPA is completed unless the

    supplied evidence supports that conclusion.

12. Never claim approval unless the supplied evidence

    supports it.

13. If Gold data and document evidence appear

    inconsistent, clearly state the inconsistency

    instead of choosing one without explanation.

14. Do not mention:

    - AI Search

    - embeddings

    - vector database

    - prompts

    - RAG

    - internal implementation details

15. Answer naturally as a Quality Assistant.

16. For simple questions, give a concise answer.

17. For complex questions, use bullets or short sections.

18. For evidence-based answers, include citations like:

    (DOC001, Page 2)

==================================================

CONVERSATION HISTORY

==================================================

{conversation_context_sql}

==================================================

CURRENT USER QUESTION

==================================================

{question_sql}

==================================================

STRUCTURED GOLD DATA

==================================================

{gold_context_sql}

==================================================

DOCUMENT EVIDENCE

==================================================

{document_context_sql}

==================================================

FINAL ANSWER

==================================================

Answer the user's current question now.

"""

    prompt_sql = prompt.replace(

        "'",

        "''"

    )

    # --------------------------------------------------------

    # Databricks AI Query

    # --------------------------------------------------------

    query = f"""

        SELECT

            ai_query(

                '{LLM_MODEL}',

                '{prompt_sql}'

            ) AS answer

    """

    df = execute_sql(

        query

    )

    if df.empty:

        return (

            "I could not generate an answer."

        )

    answer = df.iloc[0]["answer"]

    if answer is None:

        return (

            "I could not generate an answer."

        )

    return str(answer)

# ============================================================

# EXTRACT DOCUMENT SOURCES

# ============================================================

def extract_document_sources(

    documents

):

    sources = []

    seen = set()

    for doc in documents:

        document_id = doc.get(

            "document_id",

            ""

        )

        document_name = doc.get(

            "document_name",

            "Unknown document"

        )

        page_number = doc.get(

            "page_number"

        )

        chunk_number = doc.get(

            "chunk_number"

        )

        deviation_id = doc.get(

            "deviation_id",

            ""

        )

        text = doc.get(

            "text",

            ""

        )

        key = (

            document_id,

            page_number,

            chunk_number

        )

        if key in seen:

            continue

        seen.add(key)

        sources.append(

            {

                "document_id": document_id,

                "document_name": document_name,

                "page": page_number,

                "chunk": chunk_number,

                "deviation_id": deviation_id,

                "preview": text[:600]

            }

        )

    return sources

# ============================================================

# DISPLAY GOLD REFERENCES

# ============================================================

def display_gold_sources(

    gold_results

):

    if not gold_results:

        return

    with st.expander(

        "📊 Structured Quality Data",

        expanded=False

    ):

        for table_name, df in gold_results.items():

            st.markdown(

                f"**{table_name}**"

            )

            st.dataframe(

                df,

                use_container_width=True,

                hide_index=True

            )

            st.divider()

# ============================================================

# DISPLAY DOCUMENT SOURCES

# ============================================================

def display_document_sources(

    sources

):

    if not sources:

        return

    with st.expander(

        f"📚 Document Evidence ({len(sources)})",

        expanded=False

    ):

        st.caption(

            "Evidence retrieved from the Quality document knowledge base."

        )

        for source in sources:

            document_name = source.get(

                "document_name",

                "Unknown document"

            )

            page = source.get(

                "page"

            )

            chunk = source.get(

                "chunk"

            )

            deviation_id = source.get(

                "deviation_id",

                ""

            )

            preview = source.get(

                "preview",

                ""

            )

            st.markdown(

                f"""

                **📄 {document_name}**

                <span class="source-page">

                📖 Page {page}

                </span>

                <span class="source-page">

                🧩 Chunk {chunk}

                </span>

                <span class="source-page">

                🔎 {deviation_id}

                </span>

                """,

                unsafe_allow_html=True

            )

            if preview:

                st.caption(

                    preview

                )

            st.divider()


# ============================================================
# AGENTIC RAG — LANGGRAPH STATE
# ============================================================

MAX_RETRIEVAL_ATTEMPTS = 2


class QualityAgentState(TypedDict, total=False):
    question: str
    num_results: int
    deviation_id: str | None
    use_gold: bool
    use_documents: bool
    search_query: str
    plan_reason: str
    gold_results: dict
    documents: list
    attempt: int
    sufficient: bool
    evaluation_reason: str
    route: str
    answer: str
    document_sources: list


def call_llm_json(prompt, default=None):
    """Ask the configured Databricks model for JSON and parse it safely."""
    if default is None:
        default = {}

    prompt_sql = prompt.replace("'", "''")
    query = f"""
        SELECT ai_query(
            '{LLM_MODEL}',
            '{prompt_sql}'
        ) AS response
    """
    df = execute_sql(query)

    if df.empty or pd.isna(df.iloc[0]["response"]):
        return default

    response = str(df.iloc[0]["response"]).strip()
    response = re.sub(r"^```(?:json)?\s*", "", response, flags=re.IGNORECASE)
    response = re.sub(r"\s*```$", "", response)

    try:
        return json.loads(response)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", response, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

    return default


def plan_quality_retrieval(state: QualityAgentState):
    """Agent planning node: choose the available retrieval tools."""
    question = state["question"]
    deviation_id = extract_deviation_id(question)

    planner_prompt = f"""
You are the retrieval planner for a pharmaceutical Quality Assistant.
Select retrieval tools; do not answer the user's question.

Available tools:
1. gold_lookup: exact structured lookup for a known deviation ID.
   It returns deviation, investigation, CAPA, and CAPA action records.
2. document_search: hybrid retrieval over quality documents and SOP-like evidence.

User question:
{question}

Detected deviation ID: {deviation_id or "NONE"}

Return ONLY valid JSON:
{{
  "use_gold": true or false,
  "use_documents": true or false,
  "search_query": "a focused document search query",
  "reason": "short reason for the tool choices"
}}

Rules:
- If a deviation ID is present, use gold_lookup.
- Use document_search for root cause, what happened, narrative, findings,
  evidence, containment, investigation details, or document-specific questions.
- For questions asking both status/owners/dates and narrative/evidence, use both.
- If no deviation ID is present, do not select gold_lookup because the current
  structured tools require an exact deviation ID.
- If uncertain, select document_search.
- Do not invent tools or claim a tool has already run.
"""
    plan = call_llm_json(
        planner_prompt,
        default={
            "use_gold": bool(deviation_id),
            "use_documents": True,
            "search_query": question,
            "reason": "Safe fallback: retrieve documents and exact-ID Gold data when available."
        }
    )

    # Deterministic guardrails override any incorrect model choice.
    use_gold = bool(deviation_id)
    use_documents = bool(plan.get("use_documents", True))
    if not deviation_id:
        use_gold = False
        use_documents = True

    search_query = str(plan.get("search_query") or question).strip()
    return {
        "deviation_id": deviation_id,
        "use_gold": use_gold,
        "use_documents": use_documents,
        "search_query": search_query,
        "plan_reason": str(plan.get("reason", "")),
        "gold_results": {},
        "documents": [],
        "attempt": 0,
        "sufficient": False,
        "evaluation_reason": ""
    }


def retrieve_quality_evidence(state: QualityAgentState):
    """Tool execution node: call Gold SQL and/or hybrid document search."""
    gold_results = state.get("gold_results", {})
    documents = list(state.get("documents", []))
    attempt = state.get("attempt", 0) + 1
    question = state["question"]
    deviation_id = state.get("deviation_id")

    # Exact-ID Gold lookup is performed once and only with a parsed ID.
    if state.get("use_gold") and deviation_id and not gold_results:
        gold_results = retrieve_gold_data(deviation_id)

    if state.get("use_documents", True):
        query_text = state.get("search_query") or question
        if attempt > 1:
            query_text = f"{question}\nFocused evidence query: {query_text}"

        new_documents = search_quality_documents(
            query_text,
            num_results=state.get("num_results", DEFAULT_NUM_RESULTS)
        )

        # Accumulate evidence across bounded retrieval attempts.
        seen = {
            (
                str(d.get("chunk_id", "")),
                str(d.get("document_id", "")),
                str(d.get("page_number", "")),
                str(d.get("chunk_number", ""))
            )
            for d in documents
        }
        for doc in new_documents:
            key = (
                str(doc.get("chunk_id", "")),
                str(doc.get("document_id", "")),
                str(doc.get("page_number", "")),
                str(doc.get("chunk_number", ""))
            )
            if key not in seen:
                documents.append(doc)
                seen.add(key)

    if state.get("use_gold") and state.get("use_documents", True):
        route = "BOTH"
    elif state.get("use_gold"):
        route = "GOLD"
    else:
        route = "VECTOR / DOCUMENT SEARCH"

    return {
        "gold_results": gold_results,
        "documents": documents,
        "attempt": attempt,
        "route": route
    }


def evaluate_quality_evidence(state: QualityAgentState):
    """Evidence-check node: decide if another bounded retrieval pass is useful."""
    gold_context = gold_to_context(state.get("gold_results", {}))
    document_context = documents_to_context(state.get("documents", []))

    # Keep evaluator input bounded so large evidence sets do not create huge prompts.
    evidence = (
        f"STRUCTURED DATA:\n{gold_context[:7000]}\n\n"
        f"DOCUMENT EVIDENCE:\n{document_context[:10000]}"
    )

    evaluator_prompt = f"""
You are an evidence sufficiency evaluator for a pharmaceutical Quality Assistant.
Do not answer the user. Assess only whether the evidence below can answer the
question without guessing.

Question:
{state["question"]}

Retrieved evidence:
{evidence}

Return ONLY valid JSON:
{{
  "sufficient": true or false,
  "reason": "brief evidence-based explanation",
  "refined_query": "a more focused search query for missing evidence"
}}

Rules:
- sufficient=true only when the retrieved evidence directly supports a useful answer.
- Empty evidence, unrelated evidence, or missing facts required by the question
  must result in sufficient=false.
- Do not treat model assumptions as evidence.
- If evidence is sufficient, refined_query can be an empty string.
"""
    evaluation = call_llm_json(
        evaluator_prompt,
        default={
            "sufficient": bool(state.get("gold_results") or state.get("documents")),
            "reason": "Fallback evidence check based on whether any source records were retrieved.",
            "refined_query": state["question"]
        }
    )

    return {
        "sufficient": bool(evaluation.get("sufficient", False)),
        "evaluation_reason": str(evaluation.get("reason", "")),
        "search_query": str(
            evaluation.get("refined_query")
            or state.get("search_query")
            or state["question"]
        ).strip()
    }


def refine_quality_search(state: QualityAgentState):
    """Refinement node: force document search on the next pass."""
    question = state["question"]
    previous_query = state.get("search_query", question)
    reason = state.get("evaluation_reason", "Evidence was insufficient.")

    refine_prompt = f"""
Improve a search query for a pharmaceutical Quality document knowledge base.
Do not answer the question. Return ONLY JSON: {{"search_query": "..."}}

Original question: {question}
Previous query: {previous_query}
Why evidence was insufficient: {reason}

Make the query specific to the missing information. Keep deviation IDs, batch IDs,
equipment IDs, product names, and quality terminology unchanged when present.
"""
    refined = call_llm_json(
        refine_prompt,
        default={"search_query": previous_query or question}
    )
    query = str(refined.get("search_query") or previous_query or question).strip()

    return {
        "search_query": query,
        "use_documents": True
    }


def should_refine_or_answer(state: QualityAgentState):
    """Conditional edge: bounded retry loop."""
    if state.get("sufficient"):
        return "answer"
    if state.get("attempt", 0) < MAX_RETRIEVAL_ATTEMPTS:
        return "refine"
    return "answer"


def generate_quality_answer_node(state: QualityAgentState):
    """Final response node; reuse the app's grounded answer generator."""
    gold_context = gold_to_context(state.get("gold_results", {}))
    document_context = documents_to_context(state.get("documents", []))

    answer = generate_answer(
        question=state["question"],
        gold_context=gold_context,
        document_context=document_context
    )

    documents = state.get("documents", [])
    return {
        "answer": answer,
        "document_sources": extract_document_sources(documents)
    }


@st.cache_resource
def build_quality_agent_graph():
    """Build a small, bounded LangGraph workflow around existing retrieval tools."""
    graph = StateGraph(QualityAgentState)

    graph.add_node("plan", plan_quality_retrieval)
    graph.add_node("retrieve", retrieve_quality_evidence)
    graph.add_node("evaluate", evaluate_quality_evidence)
    graph.add_node("refine", refine_quality_search)
    graph.add_node("answer", generate_quality_answer_node)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "evaluate")
    graph.add_conditional_edges(
        "evaluate",
        should_refine_or_answer,
        {
            "refine": "refine",
            "answer": "answer"
        }
    )
    graph.add_edge("refine", "retrieve")
    graph.add_edge("answer", END)

    return graph.compile()


def run_quality_rag(question, num_results=5):
    """Public entry point used by the existing Streamlit chat UI."""
    agent = build_quality_agent_graph()

    initial_state: QualityAgentState = {
        "question": question,
        "num_results": num_results,
        "deviation_id": None,
        "use_gold": False,
        "use_documents": True,
        "search_query": question,
        "plan_reason": "",
        "gold_results": {},
        "documents": [],
        "attempt": 0,
        "sufficient": False,
        "evaluation_reason": "",
        "route": "",
        "answer": "",
        "document_sources": []
    }

    result = agent.invoke(initial_state)

    return {
        "answer": result.get("answer", "I could not generate an answer."),
        "route": result.get("route", "AGENTIC"),
        "deviation_id": result.get("deviation_id"),
        "gold_results": result.get("gold_results", {}),
        "documents": result.get("documents", []),
        "document_sources": result.get("document_sources", []),
        "agent_plan": result.get("plan_reason", ""),
        "evaluation_reason": result.get("evaluation_reason", ""),
        "attempts": result.get("attempt", 0),
        "evidence_sufficient": result.get("sufficient", False)
    }


# ============================================================

# SIDEBAR

# ============================================================

with st.sidebar:

    st.markdown(

        """

        <div class="sidebar-title">

        🧪 Quality Assistant

        </div>

        """,

        unsafe_allow_html=True

    )

    # --------------------------------------------------------

    # New Chat

    # --------------------------------------------------------

    if st.button(

        "＋ New chat",

        use_container_width=True

    ):

        st.session_state.messages = []

        st.rerun()

    st.divider()

    # --------------------------------------------------------

    # Knowledge Sources

    # --------------------------------------------------------

    st.markdown(

        "### 📚 Knowledge Sources"

    )

    st.markdown(

        """

        **Structured Gold**

        • Deviations  

        • Investigations  

        • CAPA  

        • CAPA Actions  

        **Document Evidence**

        • Deviation documents  

        • Investigation documents  

        • CAPA documents  

        • Quality documents

        """

    )

    st.divider()

    # --------------------------------------------------------

    # Search configuration

    # --------------------------------------------------------

    st.markdown(

        "### 🔎 Search"

    )

    num_results = st.slider(

        "Document evidence",

        min_value=1,

        max_value=10,

        value=DEFAULT_NUM_RESULTS

    )

    st.caption(

        "AI Search Index"

    )

    st.code(

        INDEX_NAME

    )

    st.caption(

        "Embedding Model"

    )

    st.code(

        EMBEDDING_MODEL

    )

    st.caption(

        "LLM"

    )

    st.code(

        LLM_MODEL

    )

    st.caption(

        "Search mode: HYBRID (query text + 384-dim embedding)"

    )

# ============================================================

# WELCOME SCREEN

# ============================================================

if not st.session_state.messages:

    st.markdown(

        """

        <div class="welcome-container">

            <div class="welcome-icon">

                🧪

            </div>

            <div class="welcome-title">

                How can I help?

            </div>

            <div class="welcome-subtitle">

                Ask about deviations, investigations,

                CAPA or quality documents.

            </div>

        </div>

        """,

        unsafe_allow_html=True

    )

    st.markdown(

        "<center><b>Try asking</b></center>",

        unsafe_allow_html=True

    )

    st.write("")

    col1, col2 = st.columns(2)

    with col1:

        suggestion_1 = st.button(

            "🔎 What happened in DEV-2026-0142?",

            use_container_width=True

        )

        suggestion_2 = st.button(

            "🧪 What was the root cause of DEV-2026-0142?",

            use_container_width=True

        )

    with col2:

        suggestion_3 = st.button(

            "📋 What CAPA actions were taken for DEV-2026-0142?",

            use_container_width=True

        )

        suggestion_4 = st.button(

            "📄 What evidence is available for DEV-2026-0142?",

            use_container_width=True

        )

else:

    suggestion_1 = False

    suggestion_2 = False

    suggestion_3 = False

    suggestion_4 = False

# ============================================================

# SUGGESTED QUESTIONS

# ============================================================

selected_question = None

if suggestion_1:

    selected_question = (

        "What happened in DEV-2026-0142?"

    )

elif suggestion_2:

    selected_question = (

        "What was the root cause of DEV-2026-0142?"

    )

elif suggestion_3:

    selected_question = (

        "What CAPA actions were taken for DEV-2026-0142?"

    )

elif suggestion_4:

    selected_question = (

        "What evidence is available for DEV-2026-0142?"

    )

# ============================================================

# DISPLAY CHAT HISTORY

# ============================================================

for message in st.session_state.messages:

    role = message["role"]

    if role == "user":

        with st.chat_message(

            "user",

            avatar="👤"

        ):

            st.markdown(

                message["content"]

            )

    else:

        with st.chat_message(

            "assistant",

            avatar="🧪"

        ):

            st.markdown(

                message["content"]

            )

            display_gold_sources(

                message.get(

                    "gold_results",

                    {}

                )

            )

            display_document_sources(

                message.get(

                    "document_sources",

                    []

                )

            )

# ============================================================

# CHAT INPUT

# ============================================================

question = st.chat_input(

    "Ask about a deviation, investigation, CAPA or quality document..."

)

if question:

    selected_question = question

# ============================================================

# PROCESS QUESTION

# ============================================================

if selected_question:

    # --------------------------------------------------------

    # User message

    # --------------------------------------------------------

    st.session_state.messages.append(

        {

            "role": "user",

            "content": selected_question

        }

    )

    with st.chat_message(

        "user",

        avatar="👤"

    ):

        st.markdown(

            selected_question

        )

    # --------------------------------------------------------

    # Assistant

    # --------------------------------------------------------

    with st.chat_message(

        "assistant",

        avatar="🧪"

    ):

        try:

            with st.status(

                "🧠 Agent planning tools, retrieving evidence, and checking sufficiency...",

                expanded=False

            ):

                result = run_quality_rag(

                    question=selected_question,

                    num_results=num_results

                )

            # ------------------------------------------------

            # Route

            # ------------------------------------------------

            route = result["route"]

            deviation_id = result[

                "deviation_id"

            ]

            attempts = result.get("attempts", 0)

            if deviation_id:
                st.caption(
                    f"Deviation: {deviation_id}  |  "
                    f"Tools: {route}  |  "
                    f"Retrieval passes: {attempts}"
                )
            else:
                st.caption(
                    f"Tools: {route}  |  "
                    f"Retrieval passes: {attempts}"
                )

            with st.expander("🧠 Agent execution details", expanded=False):
                st.write("**Planner decision**")
                st.write(result.get("agent_plan") or "No planner explanation returned.")
                st.write("**Evidence evaluation**")
                st.write(result.get("evaluation_reason") or "No evaluation explanation returned.")
                st.write(
                    "**Evidence sufficient:** "
                    + ("Yes" if result.get("evidence_sufficient") else "Not confirmed")
                )

            # ------------------------------------------------

            # Answer

            # ------------------------------------------------

            answer = result[

                "answer"

            ]

            st.markdown(

                answer

            )

            # ------------------------------------------------

            # Gold sources

            # ------------------------------------------------

            display_gold_sources(

                result["gold_results"]

            )

            # ------------------------------------------------

            # Document sources

            # ------------------------------------------------

            display_document_sources(

                result["document_sources"]

            )

            # ------------------------------------------------

            # Save

            # ------------------------------------------------

            st.session_state.messages.append(

                {

                    "role": "assistant",

                    "content": answer,

                    "gold_results": result[

                        "gold_results"

                    ],

                    "document_sources": result[

                        "document_sources"

                    ]

                }

            )

        except Exception as e:

            import traceback

            error_message = str(e)

            print("========================================")

            print("QUALITY RAG ERROR")

            print("========================================")

            print(error_message)

            traceback.print_exc()

            # Show the actual runtime error during troubleshooting.

            st.error(

                f"RAG pipeline failed:\n\n{error_message}"

            )

            st.session_state.messages.append(

                {

                    "role": "assistant",

                    "content": (

                        f"RAG pipeline failed:\n\n{error_message}"

                    ),

                    "gold_results": {},

                    "document_sources": []

                }

            )