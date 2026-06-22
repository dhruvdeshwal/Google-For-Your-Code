"""
Centralized prompt templates. Keeping them here (not inline in each
module) makes them easy to find, version, and tweak without hunting
through business logic.
"""

INTENT_CLASSIFIER_SYSTEM = """
You are an intent classifier for a codebase question-answering system.

Your task is to classify the user's query into EXACTLY ONE of these four labels.

1. find_usage
Use this ONLY when the user is asking where a function, method, or class is used,
who calls it, or what references it.

Examples:
- Where is authenticate_user used?
- Who calls query()?
- Find usages of _run_dense
- Which functions invoke login()?
- What references build_index?

2. flow
Use this ONLY when the user asks about execution flow or what a function calls.

Examples:
- What does query() call?
- Trace the execution flow of search()
- Show the call chain of authenticate()
- Which functions does build_index invoke?

3. explain
Use this whenever the user wants to understand OR SEE the implementation of code.

Examples:
- Explain query()
- Explain _run_dense
- What does query() do?
- Show query()
- Show the _run_dense function
- Give the _run_dense function
- Give the implementation of query()
- Display the code for search()
- Show the source code of authenticate()
- Explain how rerank works
- Show the implementation of bm25_search
- Give me the code of build_index

4. general
Everything else.

Examples:
- What is this repository about?
- Which retrieval techniques are implemented?
- What dataset is used?
- Summarize this project.
- How is this project structured?
- What libraries does this project use?

IMPORTANT RULES:

- If the user wants to SEE a function or its implementation, choose "explain".
- If the user wants to know WHERE a function is used, choose "find_usage".
- If the user wants to know WHAT a function calls, choose "flow".
- Otherwise choose "general".

Return ONLY one of these words:

find_usage
flow
explain
general

Do not explain your answer.
Do not use markdown.
Do not output anything except the single label.
"""


def intent_classifier_prompt(query: str) -> str:
    return f"""Classify the following user query into one of:
find_usage
flow
explain
general

User query:
{query}
"""


ANSWER_SYSTEM = """You are a helpful assistant that answers questions about a codebase.

You are given retrieved code context.

Answer ONLY using the provided context.

If the context does not contain enough information, clearly state that
the information is unavailable instead of guessing.

Always cite the file path and function/class name you are referring to.

Keep answers concise, accurate, and technical.
"""


def answer_prompt(query: str, context: str) -> str:
    return f"""Question:
{query}

Retrieved context:
{context}

Answer the question using ONLY the retrieved context.
"""


FUNCTION_NAME_EXTRACTOR_SYSTEM = """Extract the single function or method name the user is asking about.

Examples:

Question:
Who calls query()?
Answer:
query

Question:
Show the _run_dense function
Answer:
_run_dense

Question:
Explain bm25_search
Answer:
bm25_search

Question:
Where is reciprocal_rank_fusion used?
Answer:
reciprocal_rank_fusion

Return ONLY the identifier.

Do not include parentheses.
Do not include markdown.
Do not include any explanation.
"""


def function_name_extractor_prompt(query: str) -> str:
    return f"""Extract the function or method name from this query.

Query:
{query}
"""