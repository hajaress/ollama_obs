from deepeval.models.base_model import DeepEvalBaseLLM
from langchain_ollama import ChatOllama
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

# metric = AnswerRelevancyMetric(
#     threshold=0.7
# )
from deepeval.models.base_model import DeepEvalBaseLLM
from langchain_ollama import ChatOllama


class OllamaModel(DeepEvalBaseLLM):

    def __init__(self, model_name="llama3.2:latest"):
        self.model_name = model_name
        self.model = self.load_model()

    def load_model(self):
        return ChatOllama(
            model=self.model_name,
            temperature=0
        )

    def generate(self, prompt: str) -> str:
        response = self.model.invoke(prompt)
        return response.content

    async def a_generate(self, prompt: str) -> str:
        response = await self.model.ainvoke(prompt)
        return response.content

    def get_model_name(self):
        return self.model_name


# Initialize model
# ollama_model = OllamaModel()
# class OllamaModel(DeepEvalBaseLLM):

#     def __init__(self):
#         self.model = ChatOllama(model="llama3.2:latest")

#     def generate(self, prompt: str) -> str:
#         return self.model.invoke(prompt).content

#     async def a_generate(self, prompt: str) -> str:
#         return self.generate(prompt)

#     def get_model_name(self):
#         return "llama3.2:latest"

ollama_model = OllamaModel()
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

metric = AnswerRelevancyMetric(
    model=ollama_model
)

test_case = LLMTestCase(
    input="What is RAG?",
    actual_output="RAG stands for Retrieval Augmented Generation."
)

score = metric.measure(test_case)

print(score)