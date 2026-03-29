"""
RAG Query CLI
-------------
Interactive terminal chat over your paper corpus.
Loads the vector store and LLM, then enters a query loop.

Usage:
    python query.py
    python query.py --config config.yaml
    python query.py --no-llm    # retrieval only, no generation (faster for testing)
"""

import argparse
import yaml
from typing import List, Dict

from utils.vectorstore import VectorStore
from models.llm import LLM, build_prompt


BANNER = """
================================================
|           RAG Paper Search CLI               |
|   Type your question and press Enter.        |
|   Commands:  /sources  /clear  /quit         |
================================================
"""


def format_sources(results: list) -> str:
    """Format retrieved chunks for display."""
    lines = ["\n── Retrieved Sources ──────────────────────"]
    for i, (chunk, score) in enumerate(results):
        title  = chunk.title  if chunk.title  else chunk.source
        author = chunk.authors if chunk.authors else ''
        lines.append(f"\n[{i+1}] {title}")
        if author:
            lines.append(f"    Authors: {author}")
        if chunk.page:
            lines.append(f"    Page: {chunk.page}  |  Score: {score:.3f}")
        lines.append(f"    ...{chunk.text[:200].strip()}...")
    lines.append("────────────────────────────────────────\n")
    return '\n'.join(lines)


def run_cli(config: dict, use_llm: bool = True):
    print(BANNER)

    # Load vector store
    store = VectorStore(config)
    store.load()

    # Load LLM
    llm = None
    if use_llm:
        llm = LLM(config)

    show_sources = config['cli']['show_sources']
    history: List[Dict] = []

    print("\nReady. Ask anything about your paper corpus.\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not query:
            continue

        # ── Commands ──────────────────────────────────────────────
        if query == '/quit':
            print("Goodbye.")
            break

        if query == '/clear':
            history.clear()
            print("Conversation history cleared.\n")
            continue

        if query == '/sources':
            show_sources = not show_sources
            print(f"Show sources: {'on' if show_sources else 'off'}\n")
            continue

        # ── Retrieval ─────────────────────────────────────────────
        results = store.retrieve(query)

        if not results:
            print("Assistant: No relevant passages found in the corpus.\n")
            continue

        if show_sources:
            print(format_sources(results))

        # ── Generation ────────────────────────────────────────────
        if llm:
            prompt   = build_prompt(query, results, history)
            response = llm.generate(prompt)
            print(f"Assistant: {response}\n")

            # Update history
            history.append({'role': 'user',      'content': query})
            history.append({'role': 'assistant', 'content': response})

            # Trim history
            max_turns = config['cli']['max_history'] * 2
            if len(history) > max_turns:
                history = history[-max_turns:]
        else:
            # Retrieval-only mode — just show the top chunk
            top_chunk = results[0][0]
            print(f"Top match ({top_chunk.source}, p.{top_chunk.page}):")
            print(f"{top_chunk.text[:500]}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml')
    parser.add_argument('--no-llm', action='store_true',
                        help='Retrieval only — skip LLM generation')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    run_cli(config, use_llm=not args.no_llm)


if __name__ == '__main__':
    main()
