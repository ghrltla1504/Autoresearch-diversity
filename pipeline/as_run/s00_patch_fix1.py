"""AI Scientist v2의 고친 사본(AI-Scientist-v2-fix1)을 만든다. 원본은 그대로 둔다.

시험 실행(2026-11-20)에서 본 실패 세 가지에 하나씩 대응한다. 프롬프트와 절차는 건드리지 않는다.
  1) 응답이 비어서 옴: 생각 토큰이 출력 상한 4,096을 다 씀          -> 상한을 16,384로
  2) 한 응답에 행동을 둘 씀(검색 + 최종안)이라 인자 JSON이 안 읽힘   -> 첫 JSON 객체만 읽음
  3) 검색이 거절되면 대기 시간이 두 배씩 늘어 10분 넘게 기다림        -> 한 번 대기를 30초까지로

    python s00_patch_fix1.py
"""
import shutil

from config import DATA

src, dst = DATA / "AI-Scientist-v2", DATA / "AI-Scientist-v2-fix1"
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".git"))


def patch(rel, old, new):
    p = dst / rel
    s = p.read_text()
    assert s.count(old) == 1, (rel, old, s.count(old))
    p.write_text(s.replace(old, new))


patch("ai_scientist/llm.py", "MAX_NUM_TOKENS = 4096", "MAX_NUM_TOKENS = 16384")

patch("ai_scientist/perform_ideation_temp_free.py",
      '''                    # Process the action and arguments
''',
      '''                    # [study2 fix1] keep only the first JSON object of the arguments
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
        max_value=30,  # [study2 fix1]
    )''')
print("만듦:", dst)
