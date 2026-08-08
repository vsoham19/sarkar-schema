# LangSmith Connection & Observability Guide

This guide details how to connect the project to **LangSmith** to get full visual tracing, step-by-step prompt debugs, token counts, and latency metrics for the RAG pipeline.

---

## 🛠️ Step-by-Step Integration

### Step 1: Create a LangSmith Account
1. Head over to [smith.langchain.com](https://smith.langchain.com) and sign up for a free account.
2. In the bottom-left settings icon, go to **API Keys**.
3. Click **Create API Key** and copy the generated token (it will look like `lsv2_pt_...`).

---

### Step 2: Configure Environment Variables

#### A. Local Development (PowerShell)
Run these commands in your Windows PowerShell terminal before starting the project:
```powershell
# Enable LangChain v2 Tracing
$env:LANGCHAIN_TRACING_V2="true"

# Paste your copied API Key
$env:LANGCHAIN_API_KEY="your-lsv2-api-key-here"

# Set a Project Name (will be automatically created in LangSmith)
$env:LANGCHAIN_PROJECT="sarkar-schema-rag"
```

#### B. Cloud Production (Render Backend)
If deploying the backend on Render, add these variables in your **Render Environment Settings** dashboard:
1. `LANGCHAIN_TRACING_V2` = `true`
2. `LANGCHAIN_API_KEY` = `your-lsv2-api-key-here`
3. `LANGCHAIN_PROJECT` = `sarkar-schema-production`

---

### Step 3: Run and Verify
Start your local diagnostic script or backend server:
```powershell
.venv\Scripts\python.exe scripts\diagnose_rag.py
```
After the script runs, check your [LangSmith Projects Dashboard](https://smith.langchain.com). You will see a new project named **sarkar-schema-rag** populated with visual traces of your RAG queries, context lookups, and evaluation chains.

---

## 📊 What You Can Monitor in LangSmith

| Trace Details | Description |
| :--- | :--- |
| **Input Context** | Inspect the exact document snippets passed from Chroma DB into the prompt context. |
| **Formatted Prompts** | View how user queries and custom profiles are compiled into the final prompt layout. |
| **Model Response** | Verify the raw completion outputs returned by the Groq API or local Qwen model. |
| **Token Usage** | Track prompt tokens, completion tokens, and estimated cost overheads. |
| **Latency Tracking** | See individual execution durations for the hybrid retriever, reranker, and generator. |

---

## 🔍 Code Example: Dynamic Project Routing
If you want to override projects dynamically inside python code:
```python
# Pass custom project names in the configuration argument
response = chain.invoke(
    {"context": context, "question": query},
    config={"metadata": {"project_name": "custom-eval-run"}}
)
```
