"""Step 2a. Prepare the copy of AI Scientist v2 used for idea generation.

    git clone https://github.com/SakanaAI/AI-Scientist-v2 && git -C AI-Scientist-v2 checkout 96bd516
    python pipeline/patch_ai_scientist.py AI-Scientist-v2

Prompts and procedure are untouched. The changes are
  1. output limit of an LLM call 4,096 -> 16,384 tokens (reasoning tokens used up the limit and the reply came back empty);
  2. only the first JSON object of an action's arguments is read (a reply with two actions could not be parsed);
  3. the wait after a refused literature search is at most 30 seconds;
  4. Qwen3.5 122B is added to the model list;
  5. the Ollama address can be set with OLLAMA_BASE_URL (one server per GPU).
Running it twice is harmless.
"""
import sys
from pathlib import Path

root = Path(sys.argv[1])


def patch(rel, old, new):
    p = root / rel
    s = p.read_text()
    if new in s:
        return
    assert s.count(old) == 1, (rel, old, s.count(old))
    p.write_text(s.replace(old, new))


patch("ai_scientist/llm.py", "MAX_NUM_TOKENS = 4096", "MAX_NUM_TOKENS = 16384")

patch("ai_scientist/perform_ideation_temp_free.py",
      '''                    # Process the action and arguments
''',
      '''                    # [fix1] keep only the first JSON object of the arguments
                    try:
                        _i = arguments_text.index("{")
                        _, _end = json.JSONDecoder().raw_decode(arguments_text[_i:])
                        arguments_text = arguments_text[_i:_i + _end]
                    except ValueError:
                        pass

                    # Process the action and arguments
''')

patch("ai_scientist/tools/semantic_scholar.py",
      '''    @backoff.on_exception(
        backoff.expo,
        (requests.exceptions.HTTPError, requests.exceptions.ConnectionError),
        on_backoff=on_backoff,
    )''',
      '''    @backoff.on_exception(
        backoff.expo,
        (requests.exceptions.HTTPError, requests.exceptions.ConnectionError),
        on_backoff=on_backoff,
        max_value=30,  # [fix1]
    )''')

patch("ai_scientist/llm.py", '    "ollama/qwen3:8b",\n', '    "ollama/qwen3.5:122b",\n    "ollama/qwen3:8b",\n')
patch("ai_scientist/llm.py", 'base_url="http://localhost:11434/v1",', 'base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),')
print("patched:", root)
