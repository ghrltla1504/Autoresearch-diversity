# Scripts as run

These files are copied unchanged from the experiment code (comments in Korean, paths of our server). They are kept as a record of how the stored data were produced and are not expected to run elsewhere without editing the paths in `config.py`.

| File | Step |
|---|---|
| `s38_e06_select.py` | Selects the 100 seed papers and collects their citing papers from Semantic Scholar |
| `s00_patch_fix1.py` | Makes the patched copy of AI Scientist v2 (output limit 16,384 tokens, first JSON object of each action, at most 30 s wait after a search error) |
| `s02_run.py` | Runs the idea-generation stage of AI Scientist v2 repeatedly, one idea per run |
