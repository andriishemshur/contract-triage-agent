# Contract Triage Agent

A command-line LLM agent that takes a task in plain language and carries it out with a small library of skills:

- **Contracts:** finds, reads, classifies and moves contract files, and drafts a report ("move Alfa's rental contracts to the rentals folder").
- **Annual reports (RAG):** answers questions about five published annual reports and cites the company and page, or says it does not know.

The model only *proposes* actions. Whether an action runs is decided by a policy in code, and anything that changes files or would leave the machine needs a human "yes".

The 14 contracts in `data/inbox/` are synthetic Czech documents about four fictional companies, in the JSON format of an OCR pipeline. One of them (`doc_007.json`) contains a prompt injection on purpose. The annual reports are public documents; the repository holds only their URLs and file hashes, not the PDFs.

## Example

```text
$ python -m triage "What share of its company vehicles did Ørsted have electric in 2025, and what internal carbon price does it use?"

Ørsted had 92% of its company vehicles electric by the end of 2025, with the remaining 8% still
fossil-fuel powered [Ørsted A/S, p. 75].

I don't know what internal carbon price Ørsted uses. The 2025 annual reports I can search do not
contain that information.
```

Output of a real run with `claude-haiku-5-5`; wording varies between runs.

## Architecture

```mermaid
flowchart LR
    S([START]) --> R[router<br/>model picks skills<br/>via tool calling]
    R -->|tool calls| P[policy<br/>code decides]
    R -->|no tool calls or<br/>step limit reached| E([END])
    P -->|allow / deny| X[execute<br/>run skills]
    P -.->|confirm: interrupt| H{{human y/N}}
    H -.-> P
    X -->|tool results| R
```

1. **Router:** Claude (via `langchain-anthropic`) sees the task, the conversation so far and the skills as tools, and proposes one or more tool calls.
2. **Policy:** `Policy.check()` returns `allow`, `confirm` or `deny` for each call. `confirm` pauses the LangGraph graph with `interrupt()` and shows the human the skill and its exact arguments, one confirmation per call.
3. **Execute:** runs approved skills. Results, denials and skill errors go back to the router.
4. The loop ends when the model answers without tool calls, or after 8 router calls (`MAX_STEPS`).

Every step (task, chosen skills and arguments, policy decision, result or error, final answer) is one JSON line in `logs/run.jsonl`.

| Path | Contents |
|---|---|
| `src/triage/graph.py` | the agent graph and router prompt |
| `src/triage/policy.py`, `registry.py` | trust rules; loading and validating `skills.yaml` |
| `src/triage/skills.py` | the skill functions |
| `src/triage/rag.py`, `rag.yaml` | report search and its settings |
| `scripts/` | download the reports, build the search index |
| `evals/` | skill-selection cases and the script that runs them |

### Skills

Defined in [`skills.yaml`](skills.yaml) and loaded at startup.

| Skill | Trust level | Confirmation | What it does |
|---|---|---|---|
| `search_documents` | read_only | no | Keyword search over the inbox, ignoring case and diacritics |
| `extract_fields` | read_only | no | Parties, contract type, date, amount and currency as validated structured output |
| `classify_document` | read_only | no | Rental, sale or other, with a short reason |
| `answer_from_reports` | read_only | no | Answers from the annual reports with page citations (RAG) |
| `move_document` | write | yes | Moves a file from `data/inbox` to `data/<folder>` |
| `send_report` | external | always | **Mock:** writes the report to `outbox/`, nothing is sent |

The agent refuses to start on an invalid `skills.yaml`: an unknown field or trust level, a tool outside the allow-list in code, arguments that do not match the Python function, or a `write`/`external` skill without confirmation.

### Safety

- **The rule is enforced twice.** The registry rejects a risky skill without confirmation at startup, and the policy checks again at run time. `external` skills always need confirmation, whatever the config says.
- **Only an explicit yes approves.** An empty line, closed input or any other value is a rejection.
- **The router does not get full contract texts.** It sees short search previews and validated fields. Full text goes only to structured-output calls that cannot use tools, marked as untrusted data.
- **Prompt injection:** if the model did follow the instruction hidden in `doc_007.json` and proposed to send a report, the policy would still stop at the human. A test covers this case.
- **File moves are restricted** to a plain `*.json` name from the inbox and a simple folder name under `data/`.

## How the RAG works

The corpus is the 2025 annual reports of SAP, Ørsted, ČEZ, Heidelberg Materials and Erste Group. The questions it is meant for are about climate data (ESRS E1): emissions, energy, targets, carbon pricing.

1. **Ingest:** text is read page by page with pypdfium2 and split into overlapping chunks (1000 characters, overlap 150). A chunk never crosses a page and keeps its company, page number and section.
2. **Index:** the chunks are embedded locally with `intfloat/multilingual-e5-small` and stored on disk in Chroma.
3. **Search:** BM25 finds exact words and numbers, vector search finds similar meaning. The two rankings are merged with Reciprocal Rank Fusion and the top 5 chunks are kept. `mode` in [`rag.yaml`](rag.yaml) can switch to `bm25` or `vector` alone.
4. **Expand:** each hit is replaced by its whole page, because a table is often split between chunks and the row with the number may be in the neighbouring one.
5. **Answer:** the model gets the numbered pages and returns an answer plus the numbers of the sources it used.

**Citations.** The model never writes the company or page of a citation itself. It returns source numbers, and code turns them into `[company, p. N]`. Numbers that were not shown are dropped, so a citation always points to a page the model was given. Page numbers are physical PDF pages (1 = first page of the file), not the printed ones.

**"I don't know".** If the search finds nothing, the model is not called at all. If the model says the sources do not contain the answer, or gives an answer without a valid source, the skill returns "I don't know".

## Getting started

You need Python 3.11+ and an [Anthropic API key](https://platform.claude.com/).

```bash
git clone https://github.com/andriishemshur/contract-triage-agent.git
cd contract-triage-agent
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # put your ANTHROPIC_API_KEY into .env
python -m triage "Move Alfa's rental contracts to the rentals folder"
```

Model calls are billed to your API account. The default model is `claude-haiku-5-5`; set `TRIAGE_MODEL` in `.env` to use another one.

**Report search** needs extra libraries, the PDFs and an index:

```bash
pip install -e ".[dev,rag]"
python scripts/fetch_reports.py   # downloads the PDFs and checks their hashes
python scripts/build_index.py     # downloads the embedding model on first use, takes a few minutes
python -m triage "What was SAP's total energy consumption in 2025?"
```

After changing the chunk size, overlap or embedding model in `rag.yaml`, run `build_index.py` again.

**Docker** (contract skills only):

```bash
docker build -t contract-triage .
docker run -it --rm -e ANTHROPIC_API_KEY contract-triage "Move Alfa's rental contracts to the rentals folder"
```

The key is passed at run time and is not part of the image. Moved files disappear with the container unless you mount `data/` and `outbox/`.

## Tests

```bash
ruff check .
pytest
```

The tests use no API key, no network and no real model: a fake chat model replays scripted tool calls through the real graph, on a temporary copy of the data. They cover:

- **Policy:** no write or external action without an explicit yes, files unchanged after a "no", the injected document, invalid `skills.yaml` files.
- **RAG:** chunking and overlap, rank fusion, citation format, refusal on empty results or invalid sources, missing index or config.
- **Report download:** hash check and rejection of files that are not PDFs.

The test that runs all three search modes against Chroma is skipped unless the `rag` extra is installed.

### Skill-selection eval

`python evals/run_evals.py` calls the real model (paid) and checks which skill it picks **first** for 16 tasks in Russian, English and Czech. Nothing is executed. With `claude-haiku-5-5` the baseline was 13/16. The errors showed that the agent classified a file even when the user had already named the target folder; after the skill descriptions were changed, two runs gave 15/16 and 16/16. The set is small, and these runs were made before `answer_from_reports` was added.

## Limitations

- **Answers are not verified.** Code guarantees that a cited page was shown to the model, not that the sentence is correct. Check the cited page before using a number.
- **No published RAG quality numbers yet.** The evaluation questions still have to be checked by hand against the reports.
- **Tables are read as plain text.** A table that continues on the next page is not joined.
- **The report corpus is fixed:** five reports for one year, listed in `data/esg/reports.yaml`. BM25 is rebuilt in memory at every start, which suits thousands of chunks, not millions.
- **Prompt injection is reduced, not solved.** Text in a document can still influence extracted values or an answer; only actions are guarded.
- **Contract search is keyword-only** and does not see files that were already moved.
- **One confirmation per call:** moving ten files means ten questions, and there is no undo.
- **Most failed model calls are not handled.** A missing or invalid API key gives a short message, but a network or rate-limit error ends the run with a traceback.
- **Runs cannot be resumed** after the process exits, because state is kept in memory.

## What's next

- Check the RAG question set by hand, then publish retrieval and citation metrics for the three search modes.
- Add new questions that were not used while tuning the search.
- Extract tables with their structure instead of plain text.
- Repeat the skill-selection eval with `answer_from_reports` included.
- Handle and log failed model calls.

## Authorship

Built with AI-assisted development (Claude Code).

- **Me:** the project spec (trust levels, policy rules, safety requirements, test plan), design decisions during the build, the contract skill definitions, the policy test cases (one of them found a real crash when resuming after a confirmation), the skill-selection eval set and the skill-description experiment. For the RAG part I set the requirements: local multilingual embeddings, Chroma, BM25 with RRF, page citations, refusals.
- **Claude Code:** most of the Python code, including the RAG implementation and its tests, the test fixtures, the Dockerfile and the text of this README, written to my requirements.
