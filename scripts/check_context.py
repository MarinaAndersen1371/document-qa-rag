from document_qa.generation.context import build_context

retrieved_chunks = [
    {
        "content": "Employees may work remotely up to three days per week.",
        "metadata": {
            "source": "employee_handbook.pdf",
            "page": 1,
        },
        "distance": 0.071,
    },
    {
        "content": "MFA is mandatory outside the corporate network.",
        "metadata": {
            "source": "it_security_policy.txt",
        },
        "distance": 0.12,
    },
]

context = build_context(retrieved_chunks)

print(context)
