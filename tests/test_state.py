from app.graph.state import TriageState


def test_triage_state() -> None:
    """
    Verify that the Task 1 LangGraph state can be imported
    and contains the expected fields.
    """

    expected_fields = {
        "ticket",
        "classification",
        "retrieved_results",
        "knowledge_base_match",
        "routing",
        "response",
    }

    actual_fields = set(
        TriageState.__annotations__.keys()
    )

    assert actual_fields == expected_fields

    print("TriageState structure validation passed.")
    print(
        "Fields:",
        ", ".join(sorted(actual_fields)),
    )


if __name__ == "__main__":
    test_triage_state()