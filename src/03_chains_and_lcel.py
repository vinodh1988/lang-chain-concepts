from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from common.models import get_chat_model


if __name__ == "__main__":
    llm = get_chat_model()

    normalize = RunnableLambda(lambda x: {"topic": x.strip().lower()})

    prompt = ChatPromptTemplate.from_template(
        "Give a practical example where '{topic}' is useful in an LLM app."
    )

    chain = normalize | prompt | llm | StrOutputParser()
    answer = chain.invoke("Tool calling")
    print(answer)
