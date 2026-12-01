from document_qa.generation.llm import OllamaLLM

llm = OllamaLLM()

response = llm.generate(
    "In one sentence, explain what Retrieval-Augmented Generation is."
)

print("Generated response:")
print(response)
