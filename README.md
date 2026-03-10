# PDF → Embeddings → Pinecone Vector Index (LangChain + Gemini)

## Overview

This project indexes the contents of a **PDF document** into a **vector database (Pinecone)** using **Google Gemini embeddings** through **LangChain**.

The pipeline performs the following steps:

1. Load a PDF file.
2. Split the text into smaller chunks.
3. Convert each chunk into a vector embedding.
4. Store those embeddings inside a Pinecone vector index.

This allows the PDF to later be used in **RAG (Retrieval-Augmented Generation)** systems where an LLM can search the document semantically and answer questions.

---

# Architecture

```
PDF
 │
 ▼
PDFLoader
 │
 ▼
Text Splitter
 │
 ▼
Gemini Embeddings
 │
 ▼
Vector Database (Pinecone)
```

Each text chunk becomes a **vector representation** stored in Pinecone.

Later you can query Pinecone with a question embedding to retrieve the most relevant chunks.

---

# Installation

Install dependencies:

```bash
npm install dotenv
npm install @langchain/community
npm install @langchain/textsplitters
npm install @langchain/google-genai
npm install @pinecone-database/pinecone
npm install @langchain/pinecone
```

---

# Environment Variables

Create a `.env` file in the root of the project.

```
GEMINI_API_KEY=your_gemini_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=your_index_name
```

These are required to connect to the **Gemini embedding API** and the **Pinecone vector database**.

---

# Project Workflow

## 1. Load the PDF

```js
const PDF_PATH = './Node.pdf';
const pdfLoader = new PDFLoader(PDF_PATH);
const rawDocs = await pdfLoader.load();
```

This reads the PDF and converts each page into a **LangChain document object**.

Debug checks:

```
Raw docs loaded: <number of pages>
First 100 chars: <preview text>
```

---

## 2. Split the Document into Chunks

```js
const textSplitter = new RecursiveCharacterTextSplitter({
  chunkSize: 1000,
  chunkOverlap: 200,
});
```

Large documents are split into overlapping chunks.

Example:

```
Chunk 1: 1 – 1000
Chunk 2: 800 – 1800
Chunk 3: 1600 – 2600
```

Overlap preserves context across chunks.

```
Chunks created: <number>
```

---

## 3. Generate Embeddings

```js
const embeddings = new GoogleGenerativeAIEmbeddings({
  apiKey: process.env.GEMINI_API_KEY,
  model: "gemini-embedding-001",
});
```

Each chunk is converted into a **numerical vector representation**.

Example debug check:

```
Embedding dimension: 3072
```

This confirms the embedding model is functioning correctly.

---

## 4. Initialize Pinecone

```js
const pinecone = new Pinecone({
  apiKey: process.env.PINECONE_API_KEY,
});

const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);
```

This connects to the Pinecone index where embeddings will be stored.

Important:
The index must already exist in Pinecone and must match the **embedding dimension** used by the model.

---

## 5. Store Embeddings in Pinecone

```js
await PineconeStore.fromDocuments(chunkedDocs, embeddings, {
  pineconeIndex,
  maxConcurrency: 5,
});
```

This step performs three operations:

1. Convert chunks → embeddings
2. Batch them
3. Upload them to Pinecone

`maxConcurrency` controls how many requests run in parallel.

---

# Running the Script

Execute the indexing script:

```bash
node indexing.js
```

Expected output:

```
Raw docs loaded: X
First 100 chars: ...
Chunks created: X
Embedding dimension: 3072
Indexing finished
```

---

# What This Enables

Once the data is indexed, you can build:

* **AI chat with your PDF**
* **Semantic document search**
* **Knowledge base assistants**
* **RAG pipelines**
* **AI documentation bots**

Typical query pipeline later becomes:

```
User Question
      │
      ▼
Embedding
      │
      ▼
Pinecone similarity search
      │
      ▼
Relevant chunks retrieved
      │
      ▼
LLM generates answer
```

---

# File Structure

```
project/
│
├── indexing.js
├── Node.pdf
├── .env
├── package.json
└── README.md
```

---

# Debug Checks Included

The script contains sanity checks:

| Debug               | Purpose                        |
| ------------------- | ------------------------------ |
| Raw docs loaded     | Ensures PDF reading works      |
| Text preview        | Confirms text extraction       |
| Chunk count         | Confirms chunking works        |
| Embedding dimension | Confirms embedding model works |

These checks help detect failures early.

---

# Notes

* Pinecone index dimension **must match the embedding dimension**.
* Gemini embedding model currently returns **3072-dimensional vectors**.
* Chunk size can be tuned depending on the document type.
* Larger chunks preserve context but increase embedding cost.

---

# Next Step (Typical)

Build the **query pipeline**:

```
User Question
 → Embed query
 → Search Pinecone
 → Send retrieved context to LLM
 → Generate answer
```

This completes a full **RAG system**.
