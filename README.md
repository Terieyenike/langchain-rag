# LangChain RAG with Conversational Memory

A hands-on Jupyter notebook that builds a **retrieval-augmented generation (RAG)** pipeline over your own documents, then upgrades it with **chat history**.

## Why This Project Matters

Stateless RAG answers each question in isolation. If a user asks *“How many…?”* and then *“Multiply that by 4,”* a plain retriever often fails because the second query has no standalone meaning in the document index. **History-aware retrieval** reformulates the latest turn into a self-contained question, combines it with prior turns, and retrieves better context—closer to how real chat apps behave.

This repo is a minimal, code-first walkthrough: load → chunk → embed (Chroma) → ask with OpenAI, then contrast **stateless** vs **conversational** RAG on the same document.

---

## Quickstart (impatient developers)

1. **Python 3.10+** and an **OpenAI API key** are required.

2. Install dependencies (from the project root):

   ```bash
   pip install pypdf docx2txt openai langchain chromadb langchain-community langchain-openai "langchain-chroma>=0.1.2" python-dotenv
   ```

3. Create a `.env` file in the project root:

   ```env
   OPENAI_API_KEY=sk-...
   ```

4. Add a document under `files/` (e.g. `files/rag_powered_by_google_search.pdf`) or change the path in the notebook.

5. Open and run `memory.ipynb` top to bottom. Restart the kernel once after installing packages if the notebook suggests it.

---

## What’s in the Notebook

| Topic | What you’ll see |
|--------|------------------|
| **Document loading** | PDF (PyPDF), Word (`.docx`), plain text (`.txt`) via LangChain loaders |
| **Chunking** | `RecursiveCharacterTextSplitter` with configurable size and ~15% overlap |
| **Vector store** | Chroma with persisted embeddings under `./chroma_db` |
| **Stateless Q&A** | `create_retrieval_chain` + `create_stuff_documents_chain` |
| **The problem** | A follow-up like *“Multiply that number by 2”* fails without memory |
| **Conversational RAG** | `create_history_aware_retriever` + manual `chat_history` (`HumanMessage` / `AIMessage`) |
| **Interactive loop** | Optional REPL-style session (`exit` / `quit` / `bye` to stop) |

---

## Configuration

The notebook uses `python-dotenv` to load environment variables:

```python
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv(), override=True)
```

Ensure `OPENAI_API_KEY` is set before calling OpenAI embeddings or chat models.

**Models used (as in the notebook):**

- Chat: `gpt-3.5-turbo`, `temperature=0.0`
- Embeddings: `text-embedding-3-small`, `dimensions=1536`

You can swap these for other OpenAI models if your account supports them.

---

## Pipeline Overview

1. **`load_document(file)`** — Picks a loader by extension and returns LangChain `Document` objects.
2. **`chunk_data(data, chunk_size=256)`** — Splits documents into chunks with overlap for better boundary coverage.
3. **`create_embeddings_chroma(chunks, persist_directory='./chroma_db')`** — Embeds chunks and persists Chroma.
4. **`load_embeddings_chroma(persist_directory='./chroma_db')`** — Reloads the store without re-embedding.
5. **`ask_and_get_answer(vector_store, q, k=3)`** — Single-turn RAG (no chat memory).

For **multi-turn** behavior, the notebook builds a chain with:

- A **contextualization** step that turns *“Multiply the answer by 4”* into something like a standalone question using prior messages.
- A **QA** step that answers from retrieved context with a short system prompt (e.g. up to three sentences).

---

## Example Behavior

### Stateless follow-up (fails without prior context)

**Question:** *How many pairs of questions and answers had the StackOverflow dataset?*  
**Model (from retrieved text):** References ~8 million pairs.

**Follow-up:** *Multiply that number by 2.*  
**Typical answer without memory:** The model may say it cannot multiply because *“that number”* is not in the retrieved snippet for this turn alone.

### With chat history (works)

After the first Q&A is appended to `chat_history`, a follow-up such as *Multiply the answer by 4* can yield a coherent numeric answer (e.g. 32 million when starting from 8 million), because the chain can use conversation context—not only the raw document hit for the short query.

### Interactive session (abbreviated)

```text
Your question:  how do ai developers deploy text chunking?
[Answer grounded in the document about RAG and chunking...]
----------------------------------------------------------------------------------------------------
Your question:  exit
Bye bye!
```

---

## Project Layout

```text
memory/
├── memory.ipynb      # Main tutorial
├── files/            # Place your PDFs, DOCX, or TXT here (create if missing)
├── chroma_db/        # Created after first embedding run (persisted vectors)
└── .env              # Your secrets (do not commit)
```

---

## Troubleshooting

| Issue | What to try |
|--------|-------------|
| `OPENAI_API_KEY` errors | Confirm `.env` path and variable name; restart kernel after changes |
| Empty or wrong retrieval | Adjust `chunk_size`, `k` in the retriever, or re-ingest after changing the file |
| Import errors after `pip install` | Kernel → Restart kernel (notebook may print a reminder) |
| Unsupported format | Use `.pdf`, `.docx`, or `.txt` only, or extend `load_document` |

---

## License

No license file is included in this repository; add one if you plan to publish or redistribute.

---

## Acknowledgments

Built with [LangChain](https://github.com/langchain-ai/langchain), [Chroma](https://www.trychroma.com/), and OpenAI APIs. The notebook is educational—review costs and data handling before production use.
