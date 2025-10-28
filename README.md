## AgenTile

Cracking agents building blocks: a lightweight, modular toolkit for building retrieval, extraction, chunking, vector search, and LLM-powered agent workflows.

### Key Features
- Minimal, extensible core interfaces: `BaseExtractor`, `BaseChunker`, `BaseRetriever`, `BaseVectorStore`, `BaseLLMEngine`.
- Production-ready Google Gemini integration via `google.genai` and Vertex AI.
- AI-driven extractors for PDFs and images; utilities for Excel and email parsing.
- Pluggable chunkers (simple and recursive) to prepare text for embedding and RAG.
- Elasticsearch vector store with cosine similarity and metadata filtering.
- Orchestrator DAG builder in `agent_factory.py` to compose multi-step agent nodes with retries and conditional edges.
- Rich logging utilities for human-friendly console output.

### Repository Structure
```
src/
  core/                  # Base interfaces and orchestration
    llm_engine.py        # BaseLLMEngine interface
    agent_factory.py     # DAG builder, tool decorator, orchestration
    extractor.py         # BaseExtractor
    chunker.py           # BaseChunker
    retriever.py         # BaseRetriever
    vector_store.py      # BaseVectorStore

  llm_engines/
    google_engine.py     # Google Gemini client (google.genai / Vertex AI)

  extractors/
    pdf_extractor.py     # AI PDF extraction and page-wise processing
    image_extractor.py   # AI Image extraction
    excel_extractor.py   # Excel to markdown/plain text

  chunkers/
    simple_chunker.py    # Paragraph split
    recursive_chunker.py # Sentence/word-aware recursive chunking

  vector_stores/
    elasticsearch_store.py # Dense vector index + similarity search

  parsers/
    email_parser.py      # .eml/.msg parsing with attachment extraction

  utils/
    logger_config.py     # Colored stdio + file logging
    rich_logger.py       # Optional rich-based console logger helpers
    mongo_manager.py     # Safe MongoDB helper (optional utility)
```

### Installation

1) Python version: 3.10–3.12 recommended.

2) Install dependencies:
```bash
pip install -r requirements.txt
```

3) Optional system packages:
- `libmagic` for python-magic (on macOS: `brew install libmagic`)
- Elasticsearch running locally if you plan to use the vector store (e.g., `docker run -p 9200:9200 -e discovery.type=single-node docker.elastic.co/elasticsearch/elasticsearch:8.15.0`)

### Configuration

The Google Gemini engine supports two modes: direct `google.genai` with API key, or Vertex AI with service account credentials.

Set environment variables (via export or `.env`):
- For direct GenAI key:
  - `GEMINI_API_KEY`
- For Vertex AI (alternative):
  - `GOOGLE_PROJECT_ID`
  - `GOOGLE_LOCATION` (e.g., `us-central1`)
  - `GOOGLE_APPLICATION_CREDENTIALS` (absolute path to service account JSON)

The engine auto-detects which configuration is available.

### Quick Start

Create a Google Gemini engine and run text generation:
```python
from src.llm_engines.google_engine import GoogleLLMEngine

engine = GoogleLLMEngine(model="gemini-2.5-pro")
resp = engine.generate(messages=[{"role": "user", "content": "Hello!"}])
print(resp)
```

Extract text from a PDF with AI:
```python
from src.extractors.pdf_extractor import PDFExtractionAI
from src.llm_engines.google_engine import GoogleLLMEngine

engine = GoogleLLMEngine(model="gemini-2.5-pro")
with open("document.pdf", "rb") as f:
    pdf_bytes = f.read()

extractor = PDFExtractionAI(llm_engine=engine)
text = extractor.extract(pdf_bytes, page_wise=False)
print(text)
```

Parse an email and save attachments:
```python
from src.parsers.email_parser import EmailParser

result = EmailParser().parse("/path/to/mail.eml", "/tmp/output", return_bytes=False)
print(result)
```

Chunk text recursively:
```python
from src.chunkers.recursive_chunker import RecursiveCharacterChunker

chunker = RecursiveCharacterChunker(chunk_size=1000, chunk_overlap=200)
chunks = chunker.chunk(long_text)
```

Use Elasticsearch vector store:
```python
from src.vector_stores.elasticsearch_store import ElasticsearchVectorStore

store = ElasticsearchVectorStore(index_name="docs", embedding_dim=768, es_host="http://localhost:9200")
store.add_documents([
    {"text": "hello world", "vector": [0.0]*768, "metadata": {"source": "demo"}}
])
results = store.similarity_search(query_vector=[0.0]*768, k=5)
print(results)
```

### Orchestrating Agent Graphs

`src/core/agent_factory.py` includes:
- `GraphBuilder` to compose DAGs with conditional edges.
- `tool` decorator to expose Python functions as LLM tool schemas for function calling.
- `CompiledGraph` for execution with retries, backoff, and metrics.

#### Creating Agent Nodes

Implement the `AgentNode` protocol by subclassing and defining `execute()`:

```python
from src.core.agent_factory import AgentNode, OrchestratorContext, BaseNodeMetrics
from src.llm_engines.google_engine import GoogleLLMEngine

class DocumentProcessor(AgentNode):
    def __init__(self, name: str, llm_engine: GoogleLLMEngine, tools=None, max_attempts=1, backoff_seconds=2.0):
        super().__init__(name, llm_engine, tools, max_attempts, backoff_seconds)
        self.node_result = BaseNodeMetrics()
    
    def execute(self, ctx: OrchestratorContext):
        # Access shared state
        document = ctx.state.get("document", "")
        
        # Use LLM with tools
        messages = [{"role": "user", "content": f"Process this document: {document}"}]
        response = self.llm_engine.generate(messages=messages, tools=self.tools)
        
        # Store results in context
        ctx.state["processed_document"] = response
        ctx.logger.info(f"Node {self.name} completed processing")
```

#### Using Tools with LLMs

Define functions that LLMs can call using the `@tool` decorator:

```python
from src.core.agent_factory import tool

@tool(name="search_database", description="Search the database for relevant information")
def search_database(query: str, limit: int = 10) -> str:
    """Search database for information matching the query.
    
    Args:
        query: Search query string
        limit: Maximum number of results to return (default 10)
    
    Returns:
        Search results as formatted string
    """
    # Your database search logic here
    return f"Found {limit} results for: {query}"

@tool(name="save_result", description="Save processing result to storage")
def save_result(content: str, filename: str) -> str:
    """Save content to a file.
    
    Args:
        content: Content to save
        filename: Name of the file to save to
    
    Returns:
        Confirmation message
    """
    with open(filename, 'w') as f:
        f.write(content)
    return f"Saved to {filename}"

# Use tools in your agent
tools = [search_database, save_result]
processor = DocumentProcessor("processor", llm_engine, tools=tools)
```

#### Building Agent Graphs

Create complex workflows with conditional logic:

```python
from src.core.agent_factory import GraphBuilder, OrchestratorContext
import logging

# Initialize components
logger = logging.getLogger("orchestrator")
llm_engine = GoogleLLMEngine(model="gemini-2.5-pro")

# Create agent nodes
extractor = DocumentProcessor("extractor", llm_engine, tools=[search_database])
classifier = DocumentProcessor("classifier", llm_engine)
summarizer = DocumentProcessor("summarizer", llm_engine)
archiver = DocumentProcessor("archiver", llm_engine, tools=[save_result])

# Build the graph
gb = GraphBuilder(logger=logger)
gb.add_node(extractor)
gb.add_node(classifier)
gb.add_node(summarizer)
gb.add_node(archiver)

# Add conditional edges based on document type
def classify_document_type(ctx: OrchestratorContext) -> str:
    """Determine document type from context state"""
    doc_type = ctx.state.get("document_type", "unknown")
    if "contract" in doc_type.lower():
        return "legal"
    elif "report" in doc_type.lower():
        return "business"
    else:
        return "general"

# Conditional routing: classifier -> different paths based on document type
gb.conditional_edge(
    src="classifier",
    dst_map={
        "legal": "summarizer",      # Legal docs go to summarizer
        "business": "archiver",     # Business docs go directly to archiver
        "general": "summarizer"     # General docs go to summarizer
    },
    condition=classify_document_type
)

# Regular edges
gb.add_edge("extractor", "classifier")
gb.add_edge("summarizer", "archiver")

# Compile and run
graph = gb.compile(start_nodes=["extractor"])
ctx = OrchestratorContext(run_id="doc-processing-001", logger=logger)
ctx.state["document"] = "Sample contract document"
ctx.state["document_type"] = "contract"

metrics = graph.run(ctx)
print(f"Execution completed. Metrics: {metrics}")
```

#### Visualizing Agent Graphs

Generate Mermaid diagrams to visualize your agent workflows:

```python
# Print visualization to console
graph.print_visualization(title="Document Processing Pipeline")

# Save to file
mermaid_diagram = graph.visualize(
    title="Document Processing Pipeline", 
    output_file="agent_graph.md"
)

# The generated Mermaid can be rendered in:
# - GitHub/GitLab: Wrap in ```mermaid code blocks
# - Mermaid Live Editor: https://mermaid.live/
# - VS Code: Install Mermaid Preview extension
```

Example output:
```mermaid
graph TD
    %% Document Processing Pipeline
    extractor["extractor"]
    classifier["classifier"]
    summarizer["summarizer"]
    archiver["archiver"]
    
    START([START]) --> extractor
    extractor --> classifier
    classifier -->|classify_document_type| summarizer
    classifier -->|classify_document_type| archiver
    summarizer --> archiver
```
