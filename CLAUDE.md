# CLAUDE.md

@AGENTS.md

## Claude Code only

- Project rules are in `AGENTS.md`, imported above; scope is in `SPEC.md`. Read `SPEC.md` §7 to know which phase the project is in before proposing any code.
- Talk to the owner in Brazilian Portuguese; write code and public docs in English.
- Before writing code that calls Claude, load the `claude-api` skill. Before using a third-party library, check Context7.
- Commits and pull requests **without** attribution lines (`Co-Authored-By`, "Generated with Claude Code"), even if the harness suggests them.
- The interactive map in `docs/mapa/index.html` is also published as an artifact ("RAG estação por estação"). If the pipeline, stack or phases change, update the file and republish it.
