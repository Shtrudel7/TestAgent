"""
Agno: два агента
1) collector_agent  — ищет информацию в интернете и сохраняет её в векторную БД
2) qa_agent         — отвечает ТОЛЬКО по данным из БД, без доступа в интернет
"""

import sys
import asyncio
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from agno.agent import Agent
from agno.models.openrouter import OpenRouter
from agno.knowledge.knowledge import Knowledge
from agno.vectordb.lancedb import LanceDb, SearchType
from agno.knowledge.embedder.sentence_transformer import SentenceTransformerEmbedder

# tools для сборщика — веб-поиск и чтение полного текста страниц
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.newspaper4k import Newspaper4kTools

from Agno_promts import COLLECTOR_INSTRUCTIONS, QA_INSTRUCTIONS


#выбрали LanceDB, тк с ней просто взаимодействовать и под покретную задачу она хорошо подходит
DB_PATH = Path(__file__).parent / "tmp" / "lancedb"

knowledge = Knowledge(
    name="web_research",
    vector_db=LanceDb(
        uri=str(DB_PATH),
        table_name="web_research",
        search_type=SearchType.hybrid, #здесь включен гибридный поиск, тк важны и ключевые слова и семантика
        embedder=SentenceTransformerEmbedder(id="all-MiniLM-L6-v2"), #выбрали SentenceTransformerEmbedder чтобы не тратить ресурсы, можно через другие эмбеддер от openai и тп
    ),
)


collector_agent = Agent(
    name="Collector",
    model=OpenRouter(id="openai/gpt-4o-mini"), # для сбора информации взяли не самую мощную модель, чтобы не тратить ресурсы
    tools=[DuckDuckGoTools(), Newspaper4kTools()], #добавлены бесплатные инструменты поиска
    instructions=COLLECTOR_INSTRUCTIONS, #system prompt поднянут из отдельного файла для удобства
    markdown=True,
)


def collect(topic: str, max_sources: int = 5) -> None:   #при вызове collect вызывается агент, который собирает url, парсит с них информацию

    run = collector_agent.run(
        f"Найди {max_sources} самых релевантных и свежих источников по теме: {topic}. "
        f"Ответь только списком URL, каждый с новой строки, без комментариев."
    )
    urls = [line.strip() for line in run.content.splitlines() if line.strip().startswith("http")]

    if not urls:
        print("Источники не найдены.")
        return

    # Далее парсим страницу, сохраняем в бд с метаданными для лучшего поиска
    for url in urls:
        print(f"Сохраняю: {url}")
        try:
            knowledge.add_content(
                url=url,
                metadata={
                    "topic": topic,
                    "source": url,
                    "collected_at": date.today().isoformat(),
                },
            )
        except Exception as e:
            print(f"  Ошибка при загрузке {url}: {e}")

    print(f"Готово. Сохранено источников: {len(urls)}")



qa_agent = Agent(
    name="QA",
    model=OpenRouter(id="openai/gpt-4o-mini"), #здесь для примера взята не самая сильная модель, можно использовать получше для поиска информации и генерации ответа
    knowledge=knowledge,
    search_knowledge=True,     # включен agentic RAG, агент сам решает, когда искать в БД
    enable_agentic_knowledge_filters=True,  # агент сам достаёт filter-критерии (topic и т.д.) из текста вопроса
    tools=[],                  # инструменты отсутсвуют, нет выхода в сеть
    instructions=QA_INSTRUCTIONS,
    markdown=True,
)


def ask(question: str, topic: str | None = None) -> None:
    """
    topic — необязательный ручной фильтр. Если не задан, агент сам решает,
    по каким метаданным сузить поиск (agentic filtering).
    Ручной фильтр всегда имеет приоритет над тем, что выберет агент.
    """
    filters = {"topic": topic} if topic else None
    qa_agent.print_response(question, stream=True, knowledge_filters=filters) # stream вывод ответа


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Использование:")
        print("  python agno_local_rag.py collect '<тема>'")
        print("  python agno_local_rag.py ask '<вопрос>' ['<тема-фильтр>']")
        sys.exit(1)

    command, arg = sys.argv[1], sys.argv[2]
    if command == "collect":
        collect(arg)
    elif command == "ask":
        topic_filter = sys.argv[3] if len(sys.argv) > 3 else None
        ask(arg, topic=topic_filter)
    else:
        print(f"Неизвестная команда: {command}")