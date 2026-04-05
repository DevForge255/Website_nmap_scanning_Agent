# AI-Powered Nmap Scanning Agent — Full Architecture Context for GitHub Copilot

## Project Overview

This is a **LangGraph-based agentic AI system** that takes a target website/IP as input,
autonomously decides which nmap scans to run, analyzes results, and generates a structured
security report. The agent uses two separate LLMs, fixed-argument tool functions, and
LangGraph's built-in loop/recursion control to avoid infinite execution.

**No MCP server.** Tools are defined as LangGraph `@tool` decorated Python functions.
**No raw nmap text to LLM.** All nmap output goes through `-oX` XML → Python parser → dict → LLM.

---

## Tech Stack

- **LangGraph** — agent loop, state management, conditional edges, recursion_limit
- **LangChain** — `@tool` decorator, `.with_structured_output()` for Pydantic parsing
- **python-nmap** or `subprocess` — to run nmap commands
- **Pydantic v2** — state schema, LLM output models (NextAction, ScanResult, FinalOutput)
- **GPT-4o-mini** — Analyzer LLM (cheap, fast, focused extraction)
- **GPT-4o** — Decision LLM (complex reasoning, reads Skill.md)
- **xml.etree.ElementTree** — parse nmap `-oX` XML output

---

## Agent Flow (Step by Step)

```
Input (target URL or IP)
  ↓
[Validator Node]
  - Check if target is in allowed scope
  - Check if running as root (required for -sS SYN scan)
  - If invalid → raise error, do NOT proceed
  ↓
[Host Discovery Tool]  ← first tool call always
  - Fixed args: nmap -sn <target> -oX /tmp/scan_<id>.xml
  - Parse XML → dict → update state
  ↓
[XML → Parser → dict]  ← Python code, NOT LLM
  - xml.etree parses nmap output
  - Produces structured dict: {host, status, ports: [{port, state, service, version}]}
  ↓
[Analyzer LLM]  ← gpt-4o-mini
  - Input: parsed dict (JSON)
  - Task: extract open/filtered/closed ports, infer firewall_blocking
  - Output: ScanResult (Pydantic, structured output)
  ↓
[LangGraph State Update]
  - ScanResult added to state
  - tool_call_id (uuid4[:8], agent-generated) appended to scan_history
  ↓
[Decision LLM]  ← gpt-4o
  - System prompt: full Skill.md content (injected at runtime)
  - Input: current ScanResult + scan_history (loop guard)
  - Output: NextAction (Pydantic) with done: bool
  ↓
[Conditional Edge]
  - If done=False → call next tool → loop back to XML parser
  - If done=True  → go to Report Generator Node
  - If recursion_count >= limit → force done=True (circuit breaker)
  ↓
[Report Generator Node]
  - LLM call: summarize all ScanResults into FinalOutput (Pydantic)
  - Human-readable security findings
  ↓
END
```

---

## Pydantic Models (Define These First)

```python
from pydantic import BaseModel
from typing import Optional

class PortInfo(BaseModel):
    port: int
    state: str        # "open" | "filtered" | "closed"
    service: str
    version: str

class ScanResult(BaseModel):
    """Output of Analyzer LLM after each tool call."""
    open_ports: list[PortInfo]
    filtered_ports: list[int]
    closed_ports: list[int]
    firewall_blocking: list[str]   # e.g. ["SYN", "ICMP"] — inferred from scan behavior

class NextAction(BaseModel):
    """Output of Decision LLM — what to do next."""
    tool_name: str          # must match one of: host_discovery, syn_scan, ack_scan,
                            #                    version_scan, nse_scan, udp_scan
    reason: str             # why this tool was chosen (logged in state)
    done: bool = False      # True = skip tool call, go to report

class FinalOutput(BaseModel):
    """Output of Report Generator Node."""
    open_ports: list[PortInfo]
    firewall_summary: str
    vulnerabilities: list[str]       # NSE findings, prefixed with "Potential:"
    recommendations: list[str]
```

---

## LangGraph State Schema

```python
from langgraph.graph import StateGraph
from typing import TypedDict, Annotated
import operator

class AgentState(TypedDict):
    target: str
    host_alive: bool
    scan_results: Annotated[list[ScanResult], operator.add]  # accumulates each scan
    scan_history: Annotated[list[str], operator.add]         # tool_call_ids, loop guard
    next_action: Optional[NextAction]
    recursion_count: int
    final_output: Optional[FinalOutput]
```

**Important:** `scan_history` is the loop guard. Decision LLM receives this list so it knows
what scans already ran. It must NOT call the same tool with the same ports twice.

---

## Tool Definitions Pattern

Every tool follows this pattern — **arguments are fixed inside the function**, LLM only
decides WHICH tool to call, not what flags to pass.

```python
from langchain_core.tools import tool
import nmap
import xml.etree.ElementTree as ET
import uuid

nm = nmap.PortScanner()

def parse_xml_output(xml_string: str) -> dict:
    """Parse nmap XML output to structured dict."""
    root = ET.fromstring(xml_string)
    result = {"ports": []}
    for host in root.findall("host"):
        status = host.find("status")
        result["status"] = status.get("state") if status is not None else "unknown"
        ports_el = host.find("ports")
        if ports_el:
            for port in ports_el.findall("port"):
                svc = port.find("service")
                result["ports"].append({
                    "port": int(port.get("portid")),
                    "state": port.find("state").get("state"),
                    "service": svc.get("name", "") if svc is not None else "",
                    "version": svc.get("version", "") if svc is not None else "",
                })
    return result

@tool
def host_discovery(target: str) -> dict:
    """
    USE WHEN: Always the first scan. Check if host is alive before any port scan.
    DO NOT USE WHEN: Host alive status already confirmed in scan_history.
    FIXED ARGS: -sn (ping scan, no port scan) + -oX for XML output.
    RETURNS: host alive/down status.
    """
    nm.scan(hosts=target, arguments="-sn")
    xml_out = nm.get_nmap_last_output()
    return parse_xml_output(xml_out)

@tool
def syn_scan(target: str, ports: str = "1-1024") -> dict:
    """
    USE WHEN: Host is alive. Fast, stealthy port scan to find open ports.
    DO NOT USE WHEN: Not running as root (requires raw socket). Use tcp_connect_scan instead.
    FIXED ARGS: -sS -T4 (SYN stealth scan, aggressive timing).
    NOTE: If many ports return filtered, firewall may be blocking SYN — use ack_scan next.
    RETURNS: Open/filtered/closed port states.
    """
    nm.scan(hosts=target, ports=ports, arguments="-sS -T4")
    return parse_xml_output(nm.get_nmap_last_output())

@tool
def tcp_connect_scan(target: str, ports: str = "1-1024") -> dict:
    """
    USE WHEN: No root privileges available. Fallback for syn_scan.
    DO NOT USE WHEN: Root is available (syn_scan is more stealthy).
    FIXED ARGS: -sT (full TCP connect scan).
    RETURNS: Open/filtered/closed port states.
    """
    nm.scan(hosts=target, ports=ports, arguments="-sT")
    return parse_xml_output(nm.get_nmap_last_output())

@tool
def ack_scan(target: str, ports: str) -> dict:
    """
    USE WHEN: Previous scan returned many FILTERED ports. Used to map firewall rules.
    DO NOT USE WHEN: No filtered ports in previous scan, or host not confirmed alive.
    FIXED ARGS: -sA (ACK scan — does NOT show open ports, only filtered vs unfiltered).
    IMPORTANT: ACK scan output tells you WHICH ports firewall blocks, not which are open.
    RETURNS: Filtered/unfiltered distinction for firewall mapping.
    """
    nm.scan(hosts=target, ports=ports, arguments="-sA")
    return parse_xml_output(nm.get_nmap_last_output())

@tool
def version_scan(target: str, ports: str) -> dict:
    """
    USE WHEN: Open ports found. Identify exact service version for vuln matching.
    DO NOT USE WHEN: No open ports found in previous scan.
    FIXED ARGS: -sV --version-intensity 5 (balanced accuracy vs speed).
    RETURNS: Service name and version string per open port.
    """
    nm.scan(hosts=target, ports=ports, arguments="-sV --version-intensity 5")
    return parse_xml_output(nm.get_nmap_last_output())

@tool
def nse_scan(target: str, ports: str, scripts: str = "vuln") -> dict:
    """
    USE WHEN: Services identified. Run targeted NSE scripts for known vulnerability patterns.
    DO NOT USE WHEN: No open ports or services found. Never run before version_scan.
    FIXED ARGS: --script={scripts} (caller passes script category or name).
    SCRIPT GUIDE:
      - http/https open  → http-headers, ssl-cert, http-shellshock
      - ftp open         → ftp-anon, ftp-bounce
      - smb open         → smb-vuln-ms17-010
      - ssh open         → ssh-auth-methods
      - default          → vuln (broad category)
    IMPORTANT: NSE output is HEURISTIC. Never report as confirmed CVE.
               Always prefix findings with "Potential vulnerability detected:".
    RETURNS: Script output per port (structured by parser).
    """
    nm.scan(hosts=target, ports=ports, arguments=f"--script={scripts}")
    return parse_xml_output(nm.get_nmap_last_output())

@tool
def udp_scan(target: str, ports: str = "53,67,68,69,123,161,500") -> dict:
    """
    USE WHEN: All TCP ports closed/filtered. Try common UDP services.
    DO NOT USE WHEN: TCP ports still unexplored, or not running as root.
    FIXED ARGS: -sU (UDP scan — slow, run on targeted ports only, not full range).
    WARNING: UDP scan is slow. Limit to top common UDP ports.
    RETURNS: UDP port states (open|filtered is common for UDP).
    """
    nm.scan(hosts=target, ports=ports, arguments="-sU")
    return parse_xml_output(nm.get_nmap_last_output())
```

---

## Skill.md — System Prompt for Decision LLM

This file is **loaded at runtime and injected as the system prompt** for the Decision LLM.
It encodes all decision logic so the LLM does not hallucinate scan strategy.

```markdown
# Nmap Agent Decision Skill

You are the decision engine of an automated network scanning agent.
You receive structured scan results and decide the next tool to call.
You must return a NextAction Pydantic object only — no free text.

## Tool Selection Rules

### Host discovery
- ALWAYS the first scan, no exceptions.
- If host is down → set done=True immediately. Do not scan further.

### Port scanning order
1. Try syn_scan first (if root available).
2. If syn_scan fails due to permissions → use tcp_connect_scan.
3. Never skip port scanning. version_scan and nse_scan require port data.

### When ports are FILTERED
- 2 possible reasons: port is actually open but firewalled, OR port is closed with firewall.
- Use ack_scan to determine WHICH category.
- If ack_scan shows unfiltered → port is closed (firewall not blocking, port just closed).
- If ack_scan shows filtered → firewall is actively blocking → log in firewall_blocking.

### Firewall evasion sequence
- SYN blocked → try ack_scan to map firewall.
- ICMP blocked (ping failed but port scan works) → note in findings, not a blocker.
- If -sS blocked → fall back to -sT (tcp_connect_scan).
- Do NOT attempt fragmentation (-f) or decoy scans without explicit user permission.

### Version scanning
- Only run after at least one open port is confirmed.
- Pass only the open port numbers — do not re-scan filtered/closed ports.

### NSE script selection
- Only after version_scan confirms service name.
- Match script to service:
  - http/https → http-headers, ssl-cert
  - ftp → ftp-anon
  - smb → smb-vuln-ms17-010
  - ssh → ssh-auth-methods
  - unknown → vuln (generic)
- NSE findings are HEURISTIC. Never claim confirmed CVE.

### When to stop (done=True)
- NSE scan completed → always stop after this.
- recursion_count >= 6 → force stop (circuit breaker).
- Host is down → stop immediately.
- Same tool + same ports already in scan_history → stop (loop detected).

## Output Format
Return ONLY a valid NextAction JSON object. No explanation outside the JSON.
{
  "tool_name": "<tool_name>",
  "reason": "<one sentence why>",
  "done": false
}
```

---

## LangGraph Graph Construction

```python
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

RECURSION_LIMIT = 8

def should_continue(state: AgentState) -> str:
    if state["recursion_count"] >= RECURSION_LIMIT:
        return "report"
    if state["next_action"] and state["next_action"].done:
        return "report"
    return "tool"

builder = StateGraph(AgentState)
builder.add_node("validator",      validator_node)
builder.add_node("analyzer_llm",   analyzer_llm_node)
builder.add_node("decision_llm",   decision_llm_node)
builder.add_node("tool_executor",  tool_executor_node)
builder.add_node("report",         report_node)

builder.set_entry_point("validator")
builder.add_edge("validator",     "tool_executor")   # first tool = host_discovery
builder.add_edge("tool_executor", "analyzer_llm")
builder.add_edge("analyzer_llm",  "decision_llm")
builder.add_conditional_edges("decision_llm", should_continue, {
    "tool":   "tool_executor",
    "report": "report",
})
builder.add_edge("report", END)

graph = builder.compile(checkpointer=MemorySaver())
```

---

## Tool Call ID Generation

**Agent generates IDs — not LLM.** Prevents hallucinated or colliding IDs.

```python
import uuid

def generate_tool_call_id() -> str:
    return str(uuid.uuid4())[:8]

# In tool_executor_node, after tool runs:
state["scan_history"].append(f"{tool_name}::{generate_tool_call_id()}")
```

---

## Analyzer LLM Node

```python
from langchain_openai import ChatOpenAI

analyzer_llm = ChatOpenAI(model="gpt-4o-mini").with_structured_output(ScanResult)

def analyzer_llm_node(state: AgentState) -> AgentState:
    last_raw = state["last_raw_output"]   # dict from XML parser
    prompt = f"""
Given this nmap scan output (already parsed from XML):
{last_raw}

Extract and return:
- open_ports: list of ports with state=open, include service and version
- filtered_ports: port numbers with state=filtered
- closed_ports: port numbers with state=closed
- firewall_blocking: infer which scan types are being blocked
  (e.g. if SYN scan returns all filtered → ["SYN"])
  (e.g. if no response to ICMP → ["ICMP"])
  Return empty list if no firewall evidence.

Return ONLY the ScanResult JSON. No explanation.
"""
    result: ScanResult = analyzer_llm.invoke(prompt)
    return {"scan_results": [result]}
```

---

## Decision LLM Node

```python
from pathlib import Path

skill_md = Path("skill.md").read_text()   # loaded once at startup

decision_llm = ChatOpenAI(model="gpt-4o").with_structured_output(NextAction)

def decision_llm_node(state: AgentState) -> AgentState:
    latest_result = state["scan_results"][-1]
    history = state["scan_history"]
    prompt = f"""
Current scan results:
{latest_result.model_dump_json(indent=2)}

Scans already completed (do not repeat):
{history}

Recursion count: {state['recursion_count']} / 8

Decide the next action. Follow the rules in your system prompt exactly.
"""
    result: NextAction = decision_llm.invoke([
        {"role": "system", "content": skill_md},
        {"role": "user",   "content": prompt},
    ])
    return {
        "next_action":     result,
        "recursion_count": state["recursion_count"] + 1,
    }
```

---

## Key Constraints — Do Not Violate

| Constraint | Reason |
|---|---|
| `-oX` flag on every nmap call | Deterministic XML parsing, no raw text to LLM |
| `xml.etree` parses XML, not LLM | LLM parsing is unreliable and wastes tokens |
| Tool args fixed inside `@tool` function | LLM cannot change flags — only chooses tool name |
| Analyzer = gpt-4o-mini | Extraction task, does not need high reasoning |
| Decision = gpt-4o | Complex strategy with Skill.md requires strong model |
| `NextAction` and `FinalOutput` are separate Pydantic classes | LLM cannot output both simultaneously |
| `tool_call_id` generated by `uuid4`, not LLM | Prevents ID collision and hallucination |
| `scan_history` checked before every tool call | Prevents infinite loop — same tool+ports = stop |
| `recursion_count >= 8` → force report | Circuit breaker — agent cannot run forever |
| NSE findings prefixed with "Potential:" | NSE is heuristic — never claim confirmed CVE |
| `-sF` and `-sX` not used | FIN/Xmas scans give wrong results on Windows targets |
| `-sS` requires root check at validator node | Crashes without raw socket permission |

---

## File Structure

```
nmap-agent/
├── main.py                  # LangGraph graph build + invoke
├── state.py                 # AgentState TypedDict
├── models.py                # Pydantic: PortInfo, ScanResult, NextAction, FinalOutput
├── tools/
│   ├── __init__.py
│   ├── host_discovery.py
│   ├── port_scans.py        # syn, tcp_connect, ack, udp
│   ├── version_scan.py
│   ├── nse_scan.py
│   └── parser.py            # XML → dict (shared by all tools)
├── nodes/
│   ├── validator.py
│   ├── analyzer_llm.py
│   ├── decision_llm.py
│   ├── tool_executor.py
│   └── report.py
└── skill.md                 # Decision LLM system prompt (loaded at runtime)
```
