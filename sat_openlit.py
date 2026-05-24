import openlit

# Initialize observability FIRST
openlit.init()

# =====================================
# Other imports
# =====================================

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM

# =====================================
# Prompt
# =====================================

template = """Question: {question}

Answer: Let's think step by step."""

prompt = ChatPromptTemplate.from_template(template)

# =====================================
# Model
# =====================================

model = OllamaLLM(
    model="llama3.2:latest"
)

# =====================================
# Chain
# =====================================

chain = prompt | model

# =====================================
# Invoke
# =====================================

response = chain.invoke({
    "question": "What is LangChain?"
})

print(response)