from document_qa.generation.context import build_context


def test_build_context_formats_source_and_page():
    retrieved_chunks = [
        {
            "content": "MFA is mandatory outside the corporate network.",
            "metadata": {
                "source": "security_policy.pdf",
                "page": 2,
            },
        }
    ]

    context = build_context(retrieved_chunks)

    assert context == (
        "Source: security_policy.pdf, Page: 2\n"
        "MFA is mandatory outside the corporate network."
    )


def test_build_context_returns_empty_string_for_no_chunks():
    assert build_context([]) == ""


def test_build_context_formats_multiple_chunks():
    retrieved_chunks = [
        {
            "content": "First document content.",
            "metadata": {"source": "first.txt"},
        },
        {
            "content": "Second document content.",
            "metadata": {"source": "second.pdf", "page": 3},
        },
    ]

    context = build_context(retrieved_chunks)

    assert context == (
        "Source: first.txt\n"
        "First document content.\n\n"
        "---\n\n"
        "Source: second.pdf, Page: 3\n"
        "Second document content."
    )
