from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM

# template = """Question: {question}

# Answer: Let's think step by step."""

# prompt = ChatPromptTemplate.from_template(template)

# model = OllamaLLM(model="llama3.2:latest")

# chain = prompt | model

# response = chain.invoke({"question": "What is LangChain?"})
# print(response)
# # pip install loguru
# pip install prometheus_client
# pip install sentence-transformers
# pip install scikit-learn
# pip install openlit
import time
import uuid
import json

from loguru import logger

from prometheus_client import Counter
from prometheus_client import Histogram
from prometheus_client import start_http_server

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM

# ==========================================
# PROMETHEUS METRICS
# ==========================================

REQUEST_COUNT = Counter(
    'llm_requests_total',
    'Total LLM Requests'
)

REQUEST_FAILURES = Counter(
    'llm_failures_total',
    'Total Failed Requests'
)

LATENCY = Histogram(
    'llm_latency_seconds',
    'LLM Latency'
)

# Start metrics server
start_http_server(8000)

# ==========================================
# LOGGING CONFIG
# ==========================================

logger.add(
    "llm_observability.log",
    rotation="10 MB",
    serialize=True
)

# ==========================================
# PROMPT
# ==========================================

template = """
Question: {question}

Answer: Let's think step by step.
"""

prompt = ChatPromptTemplate.from_template(template)

# ==========================================
# PRIMARY MODEL
# ==========================================

primary_model = OllamaLLM(
    model="llama3.2:latest"
)

# ==========================================
# FALLBACK MODEL
# ==========================================

fallback_model = OllamaLLM(
    model="qwen3-vl:2b"
)

# ==========================================
# OBSERVABILITY FUNCTION
# ==========================================

def generate_response(question):

    trace_id = str(uuid.uuid4())

    start_time = time.time()

    REQUEST_COUNT.inc()

    try:

        logger.info({
            "trace_id": trace_id,
            "event": "request_started",
            "question": question
        })

        chain = prompt | primary_model

        response = chain.invoke({
            "question": question
        })

        latency = time.time() - start_time

        LATENCY.observe(latency)

        logger.info({
            "trace_id": trace_id,
            "event": "response_generated",
            "latency_seconds": latency,
            "response": response
        })

        return response
    
    except Exception as e:

        REQUEST_FAILURES.inc()

        logger.error({
            "trace_id": trace_id,
            "event": "primary_model_failed",
            "error": str(e)
        })

        # ==================================
        # FALLBACK MODEL
        # ==================================

        try:

            chain = prompt | fallback_model

            response = chain.invoke({
                "question": question
            })

            logger.warning({
                "trace_id": trace_id,
                "event": "fallback_triggered",
                "fallback_model": "qwen3-vl:2b"
            })

            return response

        except Exception as fallback_error:

            logger.critical({
                "trace_id": trace_id,
                "event": "fallback_failed",
                "error": str(fallback_error)
            })

            return "Unable to generate response."

# ==========================================
# RUN
# ==========================================

response = generate_response(
    "What is LangChain?"
)

print("\nFINAL RESPONSE:\n")
print(response)

