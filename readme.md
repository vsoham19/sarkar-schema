# Government Scheme Eligibility Matcher

## Project Overview

Government welfare schemes in India are spread across hundreds of central and state government portals. Citizens often struggle to identify which schemes they are eligible for, understand eligibility criteria, and navigate the application process.

This project aims to build an AI-powered Government Scheme Eligibility Matcher using Retrieval-Augmented Generation (RAG). Users will provide basic information such as age, income, category, occupation, and state, and the system will retrieve and explain relevant government schemes that match their profile.

The first version focuses on building a robust backend RAG pipeline capable of retrieving and explaining scheme information from official government documents.

---

## Problem Statement

Government scheme information is fragmented across multiple sources and often presented in lengthy PDF documents.

Challenges include:

* Discovering relevant schemes
* Understanding eligibility requirements
* Comparing multiple schemes
* Accessing accurate and up-to-date information

The goal is to simplify this process through intelligent retrieval and natural language interaction.

---

## Objectives

* Ingest government scheme documents
* Extract and process scheme information
* Build a searchable knowledge base
* Implement hybrid retrieval using vector search and keyword search
* Generate contextual responses using an LLM
* Provide scheme recommendations based on user queries

---

## Version 1 Scope

The first version will focus on:

* Document ingestion
* PDF processing
* Chunking and preprocessing
* Embedding generation
* Vector database integration
* Hybrid retrieval
* RAG pipeline
* LLM-powered question answering

Eligibility rule extraction, knowledge graphs, agentic workflows, and self-healing systems will be considered in future versions.

---

## Backend Technology Stack

### Programming Language

* Python

### Framework

* FastAPI

### RAG Framework

* LangChain

### Document Processing

* PyMuPDF

### Embedding Model

* BAAI/bge-large-en-v1.5

### Vector Database

* Pinecone

### Retrieval Strategy

* Hybrid Search
* Dense Retrieval
* Sparse Retrieval
* Metadata Filtering
* Reranking

### Large Language Model

* Qwen 3 8B Instruct

---

## Planned Backend Workflow

```text
Government Scheme Documents
            ↓
      Document Loader
            ↓
      Text Cleaning
            ↓
         Chunking
            ↓
        Embeddings
            ↓
         Pinecone
            ↓
      Hybrid Search
            ↓
         Retrieval
            ↓
        Reranking
            ↓
        Qwen LLM
            ↓
         Response
```

---

## Current Development Status

* [ ] Collect scheme documents
* [ ] Build document ingestion pipeline
* [ ] Implement preprocessing workflow
* [ ] Experiment with chunking strategies
* [ ] Generate embeddings
* [ ] Configure Pinecone
* [ ] Implement retrieval pipeline
* [ ] Integrate LLM
* [ ] Build FastAPI endpoints
* [ ] Evaluate retrieval quality
* [ ] Prepare for eligibility matching module

---

## Future Enhancements

* Eligibility Rule Engine
* Structured Metadata Extraction
* Graph RAG
* Knowledge Graphs
* Agentic Workflows
* Self-Healing Retrieval
* OCR-Based Document Verification
* State-Specific Scheme Matching

```
```

---

## Repository Structure

The project root contains the following folders:

- `data/`
   - `raw/`
      - `central/`
      - `gujarat/`
      - `misc/`
   - `processed/`
- `notebooks/`
- `src/`
- `README.md`

