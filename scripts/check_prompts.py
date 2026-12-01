from document_qa.generation.prompts import build_rag_prompt

prompt = build_rag_prompt(
    question="How many days per week can employees work remotely?",
    context=(
        "Source: employee_handbook.pdf, Page: 1\n"
        "Employees may work remotely up to three days per week "
        "with manager approval."
    ),
)

print(prompt)
