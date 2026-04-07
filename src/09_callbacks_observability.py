from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.prompts import ChatPromptTemplate

from common.models import get_chat_model


class SimpleLogHandler(BaseCallbackHandler):
    def on_llm_start(self, serialized, prompts, **kwargs):
        print("[Callback] LLM started")
        print("[Callback] Prompt:", prompts[0][:200])



    def on_llm_end(self, response, **kwargs):
        print("[Callback] LLM finished")


if __name__ == "__main__":
    llm = get_chat_model()
    prompt = ChatPromptTemplate.from_template("Explain {topic} in 3 concise bullets.")
    chain = prompt | llm

    result = chain.invoke(
        {"topic": "LangChain callbacks and tracing"},
        config={"callbacks": [SimpleLogHandler()]},
    )
    print(result.content)
