from document_qa.generation.llm import OllamaLLM
from document_qa.generation.prompts import build_rag_prompt

llm = OllamaLLM()

"""context = (
    "Source: employee_handbook.pdf, Page: 1\n"
    "Employees may work remotely up to three days per week "
    "with manager approval."
)

questions = [
    "How many days per week can employees work remotely?",
    "What is the company's parental leave policy?",
]

for question in questions:
    prompt = build_rag_prompt(question=question, context=context)
    answer = llm.generate(prompt)

    print(f"\nQuestion: {question}")
    print(f"Answer: {answer}")"""

context = (
    "Source: employee_handbook.pdf, Page: 1\n"
    "Employees may work remotely up to three days per week "
    "with manager approval."
)

prompt = build_rag_prompt(
    # question="How many days per week can employees work remotely?",
    question="What is the company's parental leave policy?",
    context=context,
)

response = llm.generate_response(prompt)
print(response)
