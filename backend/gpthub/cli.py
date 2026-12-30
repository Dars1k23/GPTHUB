import argparse
from pathlib import Path
import os
from time import perf_counter

from gpthub.rag.factory import open_engine, index_corpus
from gpthub.llm.ollama import OllamaGenerator
from gpthub.observability.request_log import RequestLog


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("corpus"),
    )

    parser.add_argument(
        "--model",
        default=os.getenv("OLLAMA_MODEL", "qwen3:8b"),
    )

    args = parser.parse_args()

    with open_engine() as engine:
        generator = OllamaGenerator(
            model=args.model,
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
        start = perf_counter()
        index_corpus(engine, args.data)
        print(f"Индексация: {perf_counter() - start:.2f} с")
        print(engine.stats())
        if not engine.documents:
            raise SystemExit("Индекс пуст.")

        rag_enabled = True
        think = False
        mode = "router"
        last_context = ""

        print("\nRAG Chat готов.")
        print("/help — список команд")

        while True:
            try:
                query = input("\nВы: ").strip()
            except (KeyboardInterrupt, EOFError):
                break

            if not query:
                continue

            if query == "/exit":
                break

            if query == "/help":
                print(
                    "/rag on       — включить RAG\n"
                    "/rag off      — отключить RAG\n"
                    "/mode router  — автоматический поиск\n"
                    "/mode dense   — семантический поиск\n"
                    "/mode bm25    — точный поиск\n"
                    "/mode rrf     — гибридный поиск\n"
                    "/think on     — включить thinking\n"
                    "/think off    — отключить thinking\n"
                    "/context      — последний контекст\n"
                    "/stats        — статистика индекса\n"
                    "/exit         — выход"
                )
                continue

            if query in ("/rag on", "/rag off"):
                rag_enabled = query.endswith("on")
                print("RAG:", rag_enabled)
                continue

            if query in ("/think on", "/think off"):
                think = query.endswith("on")
                print("Thinking:", think)
                continue

            if query.startswith("/mode "):
                selected = query.split(maxsplit=1)[1]

                if selected in {"router", "dense", "bm25", "rrf"}:
                    mode = selected
                    print("Mode:", mode)
                else:
                    print("Неизвестный режим.")

                continue

            if query == "/context":
                print(last_context or "Контекст отсутствует.")
                continue

            if query == "/stats":
                print(engine.stats())
                print(engine.embedding_model.cache_stats())
                continue

            if query.startswith("/"):
                print("Неизвестная команда. /help")
                continue

            request_log = RequestLog(query)
            try:
                context = ""
                last_context = ""

                if rag_enabled:
                    top_k = 10
                    result = engine.search(
                        query,
                        top_k=top_k,
                        mode=mode,
                    )
                    request_log.record_search(result, top_k)

                    context = result.context
                    last_context = context

                    print("\n--- Retrieval ---")
                    print("Reason:", result.route_reason)
                    print("Fallback:", result.fallback)

                    print("\nИсточники:")
                    for reference in result.references:
                        print(reference)

                    if not context.strip():
                        request_log.record_decision("no_match", "empty_context")
                        request_log.finish("no_match")
                        print("Релевантный контекст не получен.")
                        continue

                print("\nГенерация...", flush=True)

                if rag_enabled:
                    request_log.record_decision(result.retrieval_mode, "context_accepted")
                else:
                    request_log.record_decision("chat", "rag_disabled")
                request_log.start_generation()
                answer = generator.generate(
                    query=query,
                    context=context,
                    think=think,
                )
                request_log.mark_accepted(with_context=bool(context))
                request_log.finish(answer["finish_reason"])

                print("\nАссистент:\n")
                print(answer["answer"])

                print("\n--- Generation ---")
                print(f"Speed: {answer['tokens_per_second']:.2f} tok/s")
                print(f"Time: {answer['total_seconds']:.2f} s")
                print("Tokens:", answer["tokens"])

            except KeyboardInterrupt:
                request_log.finish("cancelled")
                break
            except Exception as error:
                request_log.finish("error")
                print(f"Ошибка: {error}")


if __name__ == "__main__":
    main()
