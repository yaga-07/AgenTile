from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple, Callable, Deque
import time
import logging
from collections import deque, defaultdict

from src.core.llm_engine import BaseLLMEngine


@dataclass
class OrchestratorContext:
    run_id: str
    logger: logging.Logger
    # Mutable state shared across nodes
    state: Dict[str, Any] = field(default_factory=dict)


@dataclass
class NodeStatus:
    name: str
    started_at: float
    ended_at: Optional[float] = None
    status: str = "pending"
    attempts: int = 0
    error: Optional[str] = None


@dataclass
class BaseNodeMetrics:
    metrics: Dict[str, Any] = field(default_factory=dict)

class AgentNode(Protocol):
    node_result: Optional[BaseNodeMetrics] = BaseNodeMetrics()
    def __init__(self, name: str, llm_engine: BaseLLMEngine, tools: List[tool] | None = None, max_attempts: int = 1, backoff_seconds: float = 2.0) -> None:
        self.name = name
        self.llm_engine = llm_engine
        self.tools = [get_tool_schema(tool) for tool in tools if tool.__is_tool__]
        self.max_attempts = max_attempts
        self.backoff_seconds = backoff_seconds
    
    def execute(self, ctx: OrchestratorContext) -> None:
        raise NotImplementedError

class AgentGraph:
    def __init__(self, nodes: List[AgentNode], logger: Optional[logging.Logger] = None):
        self.nodes = nodes
        self.logger = logger or logging.getLogger(__name__)
        self.metrics: List[NodeStatus] = []

    def run(self, ctx: OrchestratorContext) -> List[NodeStatus]:
        for node in self.nodes:
            m = NodeStatus(name=node.name, started_at=time.time())
            self.metrics.append(m)
            attempts = 0
            while True:
                attempts += 1
                m.attempts = attempts
                try:
                    ctx.logger.info(f"[AgentGraph] Starting node: {node.name}, attempt {attempts}")
                    node.execute(ctx)
                    m.status = "done"
                    break
                except Exception as e:
                    m.status = "error"
                    m.error = str(e)
                    ctx.logger.exception(f"[AgentGraph] Node {node.name} failed on attempt {attempts}: {e}")
                    if attempts >= node.max_attempts:
                        raise
                    time.sleep(node.backoff_seconds * attempts)
                finally:
                    m.ended_at = time.time()
        return self.metrics


# --- DAG Builder with Conditional Edges ---

Condition = Optional[Callable[[OrchestratorContext], bool]]


@dataclass
class Edge:
    src: str
    dst: str
    condition: Condition = None  # If None, treated as always True


class GraphBuilder:
    def __init__(self, logger: Optional[logging.Logger] = None):
        self._nodes: Dict[str, AgentNode] = {}
        self._adj: Dict[str, List[Edge]] = defaultdict(list)
        self._incoming: Dict[str, List[Edge]] = defaultdict(list)
        self.logger = logger or logging.getLogger(__name__)

    def add_node(self, node: AgentNode) -> "GraphBuilder":
        if node.name in self._nodes:
            raise ValueError(f"Duplicate node name: {node.name}")
        self._nodes[node.name] = node
        # ensure adjacency exists
        _ = self._adj[node.name]
        _ = self._incoming[node.name]
        return self

    def add_edge(self, src: str, dst: str, condition: Condition = None) -> "GraphBuilder":
        if src not in self._nodes or dst not in self._nodes:
            raise ValueError("Both src and dst must be added as nodes before connecting")
        edge = Edge(src=src, dst=dst, condition=condition)
        self._adj[src].append(edge)
        self._incoming[dst].append(edge)
        return self

    def conditional_edge(self, src: str, dst_map: Dict[Any, str], condition: Callable[[OrchestratorContext], Any]) -> "GraphBuilder":
        """Add a conditional edge that branches to different destinations based on condition result.
        
        Args:
            src: Source node name
            dst_map: Dictionary mapping condition result keys to destination node names
            condition: Function that takes OrchestratorContext and returns a key that maps to dst_map
        """
        if src not in self._nodes:
            raise ValueError(f"Source node '{src}' must be added before connecting")
        
        for dst in dst_map.values():
            if dst not in self._nodes:
                raise ValueError(f"Destination node '{dst}' must be added before connecting")
        
        # Create edges for each possible condition result
        for condition_key, dst in dst_map.items():
            def create_condition_check(key):
                def check_condition(ctx: OrchestratorContext) -> bool:
                    try:
                        return condition(ctx) == key
                    except Exception:
                        return False
                return check_condition
            
            edge = Edge(src=src, dst=dst, condition=create_condition_check(condition_key))
            self._adj[src].append(edge)
            self._incoming[dst].append(edge)
        
        return self

    def compile(self, start_nodes: List[str]) -> "CompiledGraph":
        for s in start_nodes:
            if s not in self._nodes:
                raise ValueError(f"Unknown start node: {s}")
        return CompiledGraph(self._nodes, self._adj, self._incoming, start_nodes, self.logger)


class CompiledGraph:
    def __init__(
        self,
        nodes: Dict[str, AgentNode],
        adj: Dict[str, List[Edge]],
        incoming: Dict[str, List[Edge]],
        start_nodes: List[str],
        logger: Optional[logging.Logger] = None,
    ):
        self.nodes = nodes
        self.adj = adj
        self.incoming = incoming
        self.start_nodes = start_nodes
        self.logger = logger or logging.getLogger(__name__)
        self.metrics: List[NodeStatus] = []

    def run(self, ctx: OrchestratorContext) -> List[NodeStatus]:
        executed: Dict[str, bool] = {name: False for name in self.nodes.keys()}
        # Determine initial active in-degree considering conditions (evaluated at runtime).
        remaining_needed: Dict[str, int] = {}
        # Start nodes need no predecessors
        for name in self.nodes.keys():
            if name in self.start_nodes:
                remaining_needed[name] = 0
            else:
                # initially unknown; will be computed when predecessors execute
                remaining_needed[name] = len(self.incoming.get(name, []))

        q: Deque[str] = deque(self.start_nodes)
        while q:
            current = q.popleft()
            if executed[current]:
                continue
            node = self.nodes[current]
            m = NodeStatus(name=node.name, started_at=time.time())
            self.metrics.append(m)
            attempts = 0
            while True:
                attempts += 1
                m.attempts = attempts
                try:
                    ctx.logger.info(f"[CompiledGraph] Starting node: {node.name}, attempt {attempts}")
                    node.execute(ctx)
                    m.status = "done"
                    break
                except Exception as e:
                    m.status = "error"
                    m.error = str(e)
                    ctx.logger.exception(f"[CompiledGraph] Node {node.name} failed on attempt {attempts}: {e}")
                    if attempts >= node.max_attempts:
                        raise
                    time.sleep(node.backoff_seconds * attempts)
                finally:
                    m.ended_at = time.time()
            executed[current] = True

            # Evaluate outgoing edges and update successors' remaining_needed
            for edge in self.adj.get(current, []):
                take = True
                if edge.condition is not None:
                    try:
                        take = bool(edge.condition(ctx))
                    except Exception:
                        take = False
                if not take:
                    # When an edge is not taken, it should not count towards required predecessors
                    # So decrement remaining_needed for the destination only if it was counted
                    if remaining_needed.get(edge.dst) and remaining_needed[edge.dst] > 0:
                        remaining_needed[edge.dst] -= 1
                    continue
                # Edge taken: decrement remaining_needed and enqueue if satisfied
                if remaining_needed.get(edge.dst) is None:
                    remaining_needed[edge.dst] = 0
                if remaining_needed[edge.dst] > 0:
                    remaining_needed[edge.dst] -= 1
                if remaining_needed[edge.dst] <= 0:
                    q.append(edge.dst)

        return self.metrics

    def visualize(self, title: str = "Agent Graph", output_file: Optional[str] = None) -> str:
        """Generate a Mermaid diagram representation of the compiled graph.
        
        Args:
            title: Title for the diagram
            output_file: Optional file path to save the Mermaid diagram
            
        Returns:
            Mermaid diagram string
        """
        mermaid_lines = [
            "graph TD",
            f"    %% {title}",
            ""
        ]
        
        # Add nodes
        for node_name in self.nodes.keys():
            # Escape special characters for Mermaid
            safe_name = node_name.replace("_", "_").replace("-", "_")
            mermaid_lines.append(f"    {safe_name}[\"{node_name}\"]")
        
        mermaid_lines.append("")
        
        # Add edges with conditions
        for src, edges in self.adj.items():
            safe_src = src.replace("_", "_").replace("-", "_")
            for edge in edges:
                safe_dst = edge.dst.replace("_", "_").replace("-", "_")
                if edge.condition is None:
                    # Unconditional edge
                    mermaid_lines.append(f"    {safe_src} --> {safe_dst}")
                else:
                    # Conditional edge - we can't show the actual condition in Mermaid
                    # but we can indicate it's conditional
                    condition_name = getattr(edge.condition, '__name__', 'condition')
                    mermaid_lines.append(f"    {safe_src} -->|{condition_name}| {safe_dst}")
        
        # Highlight start nodes
        if self.start_nodes:
            mermaid_lines.append("")
            mermaid_lines.append("    %% Start nodes")
            for start_node in self.start_nodes:
                safe_start = start_node.replace("_", "_").replace("-", "_")
                mermaid_lines.append(f"    START([START]) --> {safe_start}")
        
        mermaid_diagram = "\n".join(mermaid_lines)
        
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(mermaid_diagram)
        
        return mermaid_diagram

    def print_visualization(self, title: str = "Agent Graph") -> None:
        """Print the Mermaid diagram to console with instructions."""
        diagram = self.visualize(title)
        print("\n" + "="*60)
        print(f"MERMAID DIAGRAM: {title}")
        print("="*60)
        print("Copy the diagram below to render it:")
        print("1. GitHub/GitLab: Wrap in ```mermaid code blocks")
        print("2. Mermaid Live Editor: https://mermaid.live/")
        print("3. VS Code: Install Mermaid Preview extension")
        print("-"*60)
        print(diagram)
        print("-"*60)
        print("="*60)


# ------------------------ Tooling Decorator ------------------------
import inspect
import re
from typing import get_origin, get_args, Union


def _python_type_to_json_schema(py_type):
    """Map common Python/typing annotations to JSON Schema fragments.

    Focuses on simple, practical mappings suitable for LLM tool schemas.
    """
    if py_type is inspect._empty:
        return {"type": "string"}

    origin = get_origin(py_type)
    args = get_args(py_type)

    # Basic builtins
    if py_type in (str,):
        return {"type": "string"}
    if py_type in (int,):
        return {"type": "integer"}
    if py_type in (float,):
        return {"type": "number"}
    if py_type in (bool,):
        return {"type": "boolean"}
    if py_type in (dict, Dict):
        return {"type": "object"}
    if py_type in (list, List):
        return {"type": "array", "items": {"type": "string"}}

    # typing constructs
    if origin in (list, List):
        items_type = _python_type_to_json_schema(args[0]) if args else {"type": "string"}
        return {"type": "array", "items": items_type}

    if origin in (dict, Dict):
        # Best-effort: do not over-constrain values; many LLMs accept additionalProperties
        value_schema = _python_type_to_json_schema(args[1]) if len(args) == 2 else {"type": "string"}
        return {"type": "object", "additionalProperties": value_schema}

    # Optional[T] and Union types
    if origin in (Union,):
        sub_schemas = [_python_type_to_json_schema(a) for a in args if a is not type(None)]
        if not sub_schemas:
            return {"type": "string"}
        # If all are same primitive type, collapse
        types = {s.get("type") for s in sub_schemas if "type" in s}
        if len(types) == 1:
            return next(iter(sub_schemas))
        return {"anyOf": sub_schemas}

    # Tuple[T, ...]
    if origin in (tuple, Tuple):
        item_schemas = [_python_type_to_json_schema(a) for a in args]
        return {"type": "array", "prefixItems": item_schemas}

    # Fallback
    return {"type": "string"}


def _parse_docstring(func):
    """Parse a simple Google-style docstring.

    Returns:
        description: str
        param_docs: dict of param -> description
        returns_desc: str | None
    """
    doc = inspect.getdoc(func) or ""
    if not doc:
        return "", {}, None

    lines = doc.splitlines()
    # Description is the first contiguous non-empty block until a blank line
    desc_lines = []
    i = 0
    while i < len(lines) and lines[i].strip():
        desc_lines.append(lines[i].strip())
        i += 1
    description = " ".join(desc_lines).strip()

    # Scan for sections
    param_docs: Dict[str, str] = {}
    returns_desc: Optional[str] = None

    def consume_section(start_idx, header):
        idx = start_idx
        while idx < len(lines):
            if lines[idx].strip().startswith(header):
                idx += 1
                break
            idx += 1
        return idx

    # Parse Args:
    idx = consume_section(0, "Args:")
    if 0 < idx < len(lines):
        while idx < len(lines) and lines[idx].strip():
            # Expected format: name: description
            line = lines[idx].strip()
            m = re.match(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*(.+)", line)
            if m:
                param, desc = m.group(1), m.group(2).strip()
                param_docs[param] = desc
            idx += 1

    # Parse Returns:
    idx_r = consume_section(0, "Returns:")
    if 0 < idx_r < len(lines):
        # Capture the following non-empty line(s) until blank
        ret_lines = []
        while idx_r < len(lines) and lines[idx_r].strip():
            ret_lines.append(lines[idx_r].strip())
            idx_r += 1
        returns_desc = " ".join(ret_lines).strip() or None

    return description, param_docs, returns_desc


def _maybe_extract_enum_from_text(text: str):
    """Extract backticked enum-like values from a text, if plausible.

    Example: "value can be `a`, `b` or `c`" -> ["a", "b", "c"]
    """
    if not text:
        return None
    # backticked tokens
    candidates = re.findall(r"`([^`]+)`", text)
    # Keep words without whitespace and commas inside
    clean = [c.strip() for c in candidates if c.strip() and "," not in c and " " not in c]
    unique = []
    for c in clean:
        if c not in unique:
            unique.append(c)
    if len(unique) >= 2:
        return unique
    return None


def tool(name: Optional[str] = None, description: Optional[str] = None):
    """Decorator to attach an LLM-compatible tool schema to a function.

    The schema is derived from the function's signature, annotations, and docstring.
    Use backticked values in parameter docs to hint enums, e.g., `red`, `green`.
    """
    def decorator(func: Callable):
        sig = inspect.signature(func)
        f_name = name or func.__name__

        doc_description, param_docs, _ = _parse_docstring(func)
        final_description = description or doc_description or f_name

        properties: Dict[str, Dict[str, Any]] = {}
        required_params: List[str] = []

        for param_name, param in sig.parameters.items():
            if param_name == "self":
                continue
            ann = func.__annotations__.get(param_name, inspect._empty)
            schema = _python_type_to_json_schema(ann)

            # Add description from docstring if present
            p_desc = param_docs.get(param_name)
            if p_desc:
                schema["description"] = p_desc
                enum_vals = _maybe_extract_enum_from_text(p_desc)
                if enum_vals and schema.get("type") == "string":
                    schema["enum"] = enum_vals

            properties[param_name] = schema
            if param.default is inspect._empty:
                required_params.append(param_name)

        parameters_schema = {
            "type": "object",
            "properties": properties,
            "required": required_params or [],
        }

        tool_schema = {
            "name": f_name,
            "description": final_description,
            "parameters": parameters_schema,
        }

        # Attach metadata for later retrieval
        setattr(func, "__tool_schema__", tool_schema)
        setattr(func, "__is_tool__", True)
        return func

    return decorator


def get_tool_schema(func: Callable) -> Optional[Dict[str, Any]]:
    """Return the LLM tool schema attached to a function, if present."""
    return getattr(func, "__tool_schema__", None)
