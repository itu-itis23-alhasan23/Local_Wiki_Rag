"""Command-line REPL — secondary interface to the same pipeline."""
import argparse
import json
import sys
import uuid

from src import cache, history
from src.pipeline import RAGPipeline


HELP = (
    "Commands:\n"
    "  :reset    clear chat history for this session\n"
    "  :history  print the chat history\n"
    "  :sources  print the sources of the last answer\n"
    "  :quit     exit (also: :exit, :q, Ctrl+D)\n"
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Local Wikipedia RAG — CLI.")
    parser.add_argument("--session", default=None,
                        help="Session id (default: new UUID).")
    parser.add_argument("--show-sources", action="store_true",
                        help="Print sources after each answer.")
    parser.add_argument("--no-stream", action="store_true",
                        help="Buffer the answer instead of streaming tokens.")
    args = parser.parse_args()

    session_id = args.session or str(uuid.uuid4())
    pipeline = RAGPipeline()
    last_sources: list = []
    print(f"Local Wikipedia RAG. Session: {session_id}")
    print(HELP)

    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in (":quit", ":exit", ":q"):
            break
        if line == ":reset":
            history.clear(session_id)
            last_sources = []
            print("history cleared.")
            continue
        if line == ":history":
            for m in history.recent(session_id, n=50):
                print(f"  [{m.role}] {m.content}")
            continue
        if line == ":sources":
            if not last_sources:
                print("(no sources yet)")
            for i, s in enumerate(last_sources, start=1):
                print(f"  [{i}] {s['name']} ({s['type']}, chunk #{s['chunk_index']}) "
                      f"distance={s['distance']} — {s['source_url']}")
                print(f"      {s['snippet']}")
            continue

        last_sources = []
        cached = False
        timing = {}
        answer_parts: list[str] = []
        for ev in pipeline.ask(line, session_id, stream=True):
            t = ev["type"]
            if t == "cache_hit":
                cached = bool(ev["value"])
                if cached:
                    print("[cached]")
            elif t == "sources":
                last_sources = ev["value"]
            elif t == "token":
                answer_parts.append(ev["value"])
                if not args.no_stream:
                    sys.stdout.write(ev["value"])
                    sys.stdout.flush()
            elif t == "done":
                timing = ev["value"]["timing"]

        if args.no_stream:
            print("".join(answer_parts))
        else:
            print()  # newline after streamed tokens

        print(f"[retrieval {timing.get('retrieval_ms', 0)} ms · "
              f"generation {timing.get('generation_ms', 0)} ms · "
              f"total {timing.get('total_ms', 0)} ms]")

        if args.show_sources and last_sources:
            for i, s in enumerate(last_sources, start=1):
                print(f"  [{i}] {s['name']} ({s['type']}) — {s['source_url']}")

    print("bye.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
