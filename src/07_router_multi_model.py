from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from common.models import get_chat_model


def route_provider(question: str) -> str:
    keywords = ["cost", "cheap", "fast", "simple", "quick"]
    if any(k in question.lower() for k in keywords):
        return "gemini"
    return "openai"


if __name__ == "__main__":
    question = "Explain the tradeoff between RAG recall and precision in practical systems."
    provider = route_provider(question)

    llm = get_chat_model(provider=provider)
    prompt = ChatPromptTemplate.from_template("Answer clearly: {question}")
    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({"question": question})
    print(f"Routed to provider: {provider}")
    print(answer)
