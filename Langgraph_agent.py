"""
Langgraph: два агента
1) collector_agent  — ищет информацию в интернете и сохраняет её в векторную БД
2) qa_agent         — отвечает ТОЛЬКО по данным из БД, без доступа в интернет
"""

import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain.tools.retriever import create_retriever_tool
from langchain_community.tools import DuckDuckGoSearchResults
from langgraph.prebuilt import create_react_agent

from newspaper import Article
from Langgraph_prompts import COLLECTOR_PROMPT, QA_PROMPT




"""
Можно свободно менять, не трогая остальной код. Так же можно задать температуру (сейчас стоит на дефолте 0.7),
задать max_tokens для ответа (сейчас ограничения нет)
"""
def make_model(model_id: str = "openai/gpt-4o-mini") -> ChatOpenAI:
    return ChatOpenAI(
        model=model_id,
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY"),
    )



"""
Здесь уже используем Chroma для разнообразия. Она быстрее Lance,
тк загружует индексы в оперативку. Но мы храним все данные так же на диске в persist_directory=str(DB_PATH)
"""

DB_PATH = Path(__file__).parent / "tmp" / "chroma"

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma(
    collection_name="web_research",
    embedding_function=embeddings,
    persist_directory=str(DB_PATH),
)

#Настойка разделения текста, можно покрутить размер чанка и оверлап
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)


"""
Коллектоор ищет в интернете и возвращает список релевантных URL.
Само сохранение в БД происходит отдельным процессом
"""
collector_agent = create_react_agent(
    make_model(),
    tools=[DuckDuckGoSearchResults(output_format="list")],
    prompt=COLLECTOR_PROMPT,
)


def collect(topic: str, max_sources: int = 5) -> None:
    #Ищем в интернете и сохраняем найденные страницы в БД
    result = collector_agent.invoke(
        {"messages": [{"role": "user", "content": f"Найди {max_sources} источников по теме: {topic}"}]}
    )
    final_text = result["messages"][-1].content
    urls = re.findall(r"https?://\S+", final_text)

    if not urls:
        print("Источники не найдены.")
        return

    saved = 0
    for url in urls[:max_sources]:
        print(f"Читаю: {url}")
        try:
            article = Article(url)
            article.download()
            article.parse()
        except Exception as e:
            print(f"  Не удалось прочитать {url}: {e}")
            continue

        text = article.text.strip()
        if len(text) < 200: #ограничиваем длину текста
            print(f"  Пропускаю: извлечено только {len(text)} символов")
            continue

        chunks = text_splitter.split_text(text)
        docs = [
            Document(
                page_content=chunk,
                metadata={"topic": topic, "source": url, "title": article.title or url},
            )
            for chunk in chunks
        ]
        vectorstore.add_documents(docs)
        saved += 1
        print(f"  Сохранено: {len(chunks)} чанков ({len(text)} символов)")

    print(f"Готово. Реально сохранено источников: {saved} из {len(urls)}")


"""
QA-агент, аналогично, не имеет инструментов, только поиск в БД,
поэтому создаепм ему retriever_tool для поиска
"""
retriever_tool = create_retriever_tool(
    vectorstore.as_retriever(search_kwargs={"k": 5}), #можно настраивать количества источников для генерации ответа
    name="search_knowledge_base",
    description="Ищет релевантные фрагменты в локальной базе знаний, собранной заранее.",
)

qa_agent = create_react_agent(
    make_model(),
    tools=[retriever_tool], #доступен только retriever_tool
    prompt=QA_PROMPT,
)


def ask(question: str) -> None:
    result = qa_agent.invoke({"messages": [{"role": "user", "content": question}]})
    print(result["messages"][-1].content)

"""
Другой вариант вывода ответа в виде stream

def ask(question: str) -> None:
    for message_chunk, metadata in qa_agent.stream(
        {"messages": [{"role": "user", "content": question}]},
        stream_mode="messages",
    ):
        # обращение к search_knowledge_base в чанках тоже приходят,
        # но у них нет content для текста, поэтому печатается только токены финальноого ответа
        if message_chunk.content:
            print(message_chunk.content, end="", flush=True)
    print()
"""


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Использование:")
        print("  python langgraph_local_rag.py collect '<тема>'")
        print("  python langgraph_local_rag.py ask '<вопрос>'")
        sys.exit(1)

    command, arg = sys.argv[1], sys.argv[2]
    if command == "collect":
        collect(arg)
    elif command == "ask":
        ask(arg)
    else:
        print(f"Неизвестная команда: {command}")