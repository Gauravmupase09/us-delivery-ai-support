from app.llm.llm_factory import get_llm


llm = get_llm()

response = llm.invoke(
    "Explain in one sentence what a support ticket is."
)

print("LLM response:")
print(response.content)