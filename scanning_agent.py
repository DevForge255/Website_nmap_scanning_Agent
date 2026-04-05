"""AI-powered nmap scanning agent pipeline.

This file contains the orchestrator layer (graph, state, LLM nodes, control flow).
All tool execution code is intentionally moved to tools.py.
"""

from __future__ import annotations

# argparse enables CLI usage: python scanning_agent.py <target>
import argparse
# ipaddress is used for safe CIDR and IP scope checks.
import ipaddress
# json is used for prompt serialization and terminal output formatting.
import json
# operator.add is used with Annotated list fields for LangGraph accumulation.
import operator
# os gives access to environment variables and platform attributes.
import os
# platform helps detect OS behavior for root checks.
import platform
# re validates basic target format safely.
import re
# uuid creates agent-side tool-call IDs to avoid LLM-generated IDs.
import uuid
# pathlib lets us load skill.md cleanly.
from pathlib import Path
# typing primitives define state schema and optional values.
from typing import Annotated, Optional, TypedDict
# urlparse extracts hostname when user passes full URL.
from urllib.parse import urlparse

# ChatOpenAI provides analyzer/decision/report LLM interfaces.
from langchain_openai import ChatOpenAI
# MemorySaver enables checkpointing for graph execution.
from langgraph.checkpoint.memory import MemorySaver
# StateGraph + END define graph topology.
from langgraph.graph import END, StateGraph
# Pydantic models enforce structured outputs from LLMs.
from pydantic import BaseModel, Field
# load_dotenv automatically loads env vars from .env file.
from dotenv import load_dotenv

# Import all scan tools from the dedicated tools module.
from tools import (
    ack_scan,
    host_discovery,
    nse_scan,
    syn_scan,
    tcp_connect_scan,
    udp_scan,
    version_scan,
)


# Hard circuit breaker for loop safety.
RECURSION_LIMIT = 8
# Strong reasoning model for strategy decisions.
DECISION_MODEL = "gpt-4o"
# Fast lower-cost model for extraction/analyzer step.
ANALYZER_MODEL = "gpt-4o-mini"

# Load environment variables from .env at startup.
# override=True ensures stale shell exports do not shadow .env values.
load_dotenv(override=True)


# PortInfo models normalized port-level data across all scan results.
class PortInfo(BaseModel):
    # Numeric port id.
    port: int
    # State should usually be open/filtered/closed.
    state: str
    # Service name from nmap service detection.
    service: str = ""
    # Version string when available.
    version: str = ""


# ScanResult is analyzer LLM output after each tool execution.
class ScanResult(BaseModel):
    # Rich open-port records (port + service + version).
    open_ports: list[PortInfo] = Field(default_factory=list)
    # Plain filtered port ids.
    filtered_ports: list[int] = Field(default_factory=list)
    # Plain closed port ids.
    closed_ports: list[int] = Field(default_factory=list)
    # Inferred blocked scan channels like SYN/ICMP.
    firewall_blocking: list[str] = Field(default_factory=list)


# NextAction is decision LLM output that selects next tool.
class NextAction(BaseModel):
    # Must match known tool names in this orchestrator.
    tool_name: str
    # One-line rationale for auditability.
    reason: str
    # done=True means skip tool and generate report now.
    done: bool = False


# FinalOutput is report node output returned to user.
class FinalOutput(BaseModel):
    # Consolidated open port list.
    open_ports: list[PortInfo] = Field(default_factory=list)
    # Human-readable firewall behavior summary.
    firewall_summary: str = ""
    # Heuristic findings prefixed with "Potential:".
    vulnerabilities: list[str] = Field(default_factory=list)
    # Actionable remediation recommendations.
    recommendations: list[str] = Field(default_factory=list)


# AgentState defines full LangGraph state object.
class AgentState(TypedDict):
    # Normalized target hostname/IP.
    target: str
    # Whether host has been confirmed alive.
    host_alive: bool
    # Whether root permissions are currently available.
    root_available: bool
    # Accumulated scan results over loop iterations.
    scan_results: Annotated[list[ScanResult], operator.add]
    # Accumulated signatures + call IDs for loop guarding.
    scan_history: Annotated[list[str], operator.add]
    # Current decision from Decision LLM.
    next_action: Optional[NextAction]
    # Current recursion/iteration count.
    recursion_count: int
    # Final report object.
    final_output: Optional[FinalOutput]
    # Latest parsed raw dict returned from current tool.
    last_raw_output: dict
    # Name of latest executed tool.
    last_tool_name: str
    # Signature of latest executed tool+ports+scripts.
    last_tool_signature: str


# Analyzer model enforces ScanResult output shape.
analyzer_llm = ChatOpenAI(model=ANALYZER_MODEL).with_structured_output(ScanResult)
# Decision model enforces NextAction output shape.
decision_llm = ChatOpenAI(model=DECISION_MODEL).with_structured_output(NextAction)
# Report model enforces FinalOutput output shape.
report_llm = ChatOpenAI(model=DECISION_MODEL).with_structured_output(FinalOutput)


# Normalize URL or raw target string into scan-ready host.
def _normalize_target(raw: str) -> str:
    # Parse input to detect if user passed URL instead of plain host.
    parsed = urlparse(raw)
    # If scheme exists, treat as URL path and extract hostname.
    if parsed.scheme:
        # Hostname is mandatory for valid URL target.
        if not parsed.hostname:
            raise ValueError(f"Invalid target URL: {raw}")
        # Return URL hostname only.
        return parsed.hostname
    # Otherwise return trimmed direct target.
    return raw.strip()


# Check target membership against ALLOWED_SCOPE policy string.
def _target_in_scope(target: str, allowed_scope: str) -> bool:
    # Split comma-separated scope list and remove empty tokens.
    tokens = [token.strip() for token in allowed_scope.split(",") if token.strip()]
    # No tokens means no allowed scope.
    if not tokens:
        return False

    # Try parsing target as IP for CIDR membership checks.
    target_ip: ipaddress._BaseAddress | None = None
    try:
        target_ip = ipaddress.ip_address(target)
    except ValueError:
        target_ip = None

    # Evaluate each scope token.
    for token in tokens:
        # Wildcard domain support, e.g. *.example.com.
        if token.startswith("*.") and target.endswith(token[1:]):
            return True
        # Exact string match support.
        if token == target:
            return True
        # CIDR range support for IP targets.
        if "/" in token and target_ip is not None:
            try:
                network = ipaddress.ip_network(token, strict=False)
            except ValueError:
                continue
            if target_ip in network:
                return True
    # Not in any allowed token.
    return False


# Determine whether current process has root privileges.
def _is_root_available() -> bool:
    # Windows does not use geteuid the same way for raw socket checks.
    if os.name == "nt":
        return False
    # Extra platform guard for portability.
    if platform.system().lower() == "windows":
        return False
    # On Unix-like systems, uid 0 means root.
    return os.geteuid() == 0


# Generate short tool call IDs inside agent, never from LLM.
def generate_tool_call_id() -> str:
    return str(uuid.uuid4())[:8]


# Build deterministic signature for tool loop-guard tracking.
def tool_signature(tool_name: str, ports: str = "", scripts: str = "") -> str:
    # Include ports because same tool on different ports is valid.
    base = f"{tool_name}|ports={ports or '-'}"
    # Include script profile where applicable for NSE calls.
    if scripts:
        base += f"|scripts={scripts}"
    return base


# Check if same signature already executed earlier.
def has_signature_in_history(signature: str, history: list[str]) -> bool:
    return any(item.startswith(signature + "::") for item in history)


# Convert list of integer ports to stable comma-separated string.
def join_ports(values: list[int]) -> str:
    return ",".join(str(value) for value in sorted(set(values)))


# Pick service-aware NSE script set from open services.
def choose_nse_script(open_ports: list[PortInfo]) -> str:
    # Build unique lowercase service set.
    services = {port.service.lower() for port in open_ports if port.service}
    # Prefer HTTP-focused scripts for web services.
    if any(service in {"https", "http", "ssl/http"} or "http" in service for service in services):
        return "http-headers,ssl-cert"
    # Choose FTP script for FTP service.
    if "ftp" in services:
        return "ftp-anon"
    # Choose SMB vulnerability script for SMB family services.
    if any("smb" in service or service in {"microsoft-ds", "netbios-ssn"} for service in services):
        return "smb-vuln-ms17-010"
    # Choose SSH auth methods script for SSH service.
    if "ssh" in services:
        return "ssh-auth-methods"
    # Fallback to generic vulnerability category.
    return "vuln"


# Load skill.md from disk (required runtime strategy file).
def load_skill_md() -> str:
    # Resolve skill.md from current working directory.
    skill_path = Path("skill.md")
    # Fail fast if strategy file is missing.
    if not skill_path.exists():
        raise FileNotFoundError("skill.md not found in project directory.")
    # Read decision strategy text from external file.
    return skill_path.read_text(encoding="utf-8")


# First graph node: validate target and initialize state.
def validator_node(state: AgentState) -> AgentState:
    # Normalize incoming target.
    target = _normalize_target(state["target"])

    # Guard against invalid characters in target value.
    if not re.match(r"^[a-zA-Z0-9._:-]+$", target):
        raise ValueError(f"Invalid target format: {target}")

    # Read required safety scope from environment.
    allowed_scope = os.getenv("ALLOWED_SCOPE", "").strip()
    # Refuse running without explicit scope policy.
    if not allowed_scope:
        raise ValueError(
            "ALLOWED_SCOPE is required for safety (example: 127.0.0.1,localhost,10.0.0.0/24)."
        )
    # Refuse out-of-scope targets.
    if not _target_in_scope(target, allowed_scope):
        raise ValueError(f"Target '{target}' is out of allowed scope.")

    # Return fully initialized state payload for graph runtime.
    return {
        "target": target,
        "host_alive": False,
        "root_available": _is_root_available(),
        "scan_results": [],
        "scan_history": [],
        "next_action": None,
        "recursion_count": 0,
        "final_output": None,
        "last_raw_output": {},
        "last_tool_name": "",
        "last_tool_signature": "",
    }


# Resolve concrete next tool inputs (tool name + ports + scripts).
def _resolve_next_tool_inputs(state: AgentState) -> tuple[str, str, str]:
    # First call must always be host discovery.
    if not state.get("scan_history"):
        return "host_discovery", "", ""

    # Decision node must set next_action for subsequent loops.
    action = state.get("next_action")
    if action is None:
        return "host_discovery", "", ""

    # Extract chosen tool name from decision output.
    tool_name = action.tool_name
    # Use latest scan result as context for port/script selection.
    latest = state["scan_results"][-1] if state.get("scan_results") else ScanResult()

    # Initial TCP scans use fixed range.
    if tool_name in {"syn_scan", "tcp_connect_scan"}:
        return tool_name, "1-1024", ""
    # ACK scan should only run on filtered ports from latest result.
    if tool_name == "ack_scan":
        return tool_name, join_ports(latest.filtered_ports), ""
    # Version scan should only run on open ports.
    if tool_name == "version_scan":
        return tool_name, join_ports([port.port for port in latest.open_ports]), ""
    # NSE scan should run on open ports with service-based script profile.
    if tool_name == "nse_scan":
        return tool_name, join_ports([port.port for port in latest.open_ports]), choose_nse_script(
            latest.open_ports
        )
    # UDP scan uses fixed common ports profile.
    if tool_name == "udp_scan":
        return tool_name, "53,67,68,69,123,161,500", ""

    # Fail fast on unexpected tool names.
    raise ValueError(f"Unknown tool selected by Decision LLM: {tool_name}")


# Tool executor runs exactly one tool per loop iteration.
def tool_executor_node(state: AgentState) -> AgentState:
    # Resolve concrete tool parameters from state and decision.
    tool_name, ports, scripts = _resolve_next_tool_inputs(state)
    # Build loop-guard signature for this specific call profile.
    signature = tool_signature(tool_name, ports, scripts)

    # Stop if exact signature already exists in history.
    if has_signature_in_history(signature, state.get("scan_history", [])):
        return {
            "next_action": NextAction(
                tool_name=tool_name,
                reason="Stopping because same tool + ports already executed (loop guard).",
                done=True,
            ),
            "last_tool_name": tool_name,
            "last_tool_signature": signature,
        }

    # Resolve target once for all tool calls.
    target = state["target"]

    # Dispatch to selected tool.
    if tool_name == "host_discovery":
        raw = host_discovery.invoke({"target": target})
    elif tool_name == "syn_scan":
        # Fall back to tcp_connect_scan if root is unavailable.
        if not state.get("root_available", False):
            raw = tcp_connect_scan.invoke({"target": target, "ports": ports})
            tool_name = "tcp_connect_scan"
            signature = tool_signature(tool_name, ports, scripts)
        else:
            raw = syn_scan.invoke({"target": target, "ports": ports})
    elif tool_name == "tcp_connect_scan":
        raw = tcp_connect_scan.invoke({"target": target, "ports": ports})
    elif tool_name == "ack_scan":
        if not ports:
            raise ValueError("ack_scan requested but no filtered ports available.")
        raw = ack_scan.invoke({"target": target, "ports": ports})
    elif tool_name == "version_scan":
        if not ports:
            raise ValueError("version_scan requested but no open ports available.")
        raw = version_scan.invoke({"target": target, "ports": ports})
    elif tool_name == "nse_scan":
        if not ports:
            raise ValueError("nse_scan requested but no open ports available.")
        raw = nse_scan.invoke({"target": target, "ports": ports, "scripts": scripts or "vuln"})
    elif tool_name == "udp_scan":
        raw = udp_scan.invoke({"target": target, "ports": ports or "53,67,68,69,123,161,500"})
    else:
        raise ValueError(f"Unsupported tool requested: {tool_name}")

    # Generate agent-controlled unique call id.
    call_id = generate_tool_call_id()
    # Persist signature + ID for loop detection and auditability.
    history_item = f"{signature}::{call_id}"

    # Derive host alive state from tool output status.
    host_alive = raw.get("status") == "up"
    # Return partial state update merged by LangGraph.
    return {
        "host_alive": state.get("host_alive", False) or host_alive,
        "last_raw_output": raw,
        "last_tool_name": tool_name,
        "last_tool_signature": signature,
        "scan_history": [history_item],
    }


# Analyzer node converts parsed raw output to structured ScanResult.
def analyzer_llm_node(state: AgentState) -> AgentState:
    # Retrieve latest parsed tool output.
    last_raw = state["last_raw_output"]
    # Include tool name for better firewall-behavior inference.
    last_tool_name = state.get("last_tool_name", "")

    # Build strict extraction prompt for analyzer model.
    prompt = f"""
Given this nmap scan output (already parsed from XML):
{json.dumps(last_raw, indent=2)}

Tool used: {last_tool_name}

Extract and return:
- open_ports: list of ports with state=open, include service and version
- filtered_ports: port numbers with state=filtered
- closed_ports: port numbers with state=closed
- firewall_blocking: infer which scan types are being blocked
  (e.g. if SYN scan returns all filtered -> [\"SYN\"])
  (e.g. if no response to ICMP -> [\"ICMP\"])
  Return empty list if no firewall evidence.

Return ONLY the ScanResult JSON. No explanation.
"""
    # Invoke analyzer model with structured output contract.
    result: ScanResult = analyzer_llm.invoke(prompt)
    # Append latest result to scan_results accumulator.
    return {"scan_results": [result]}


# Decision node decides next tool based on latest result and history.
def decision_llm_node(state: AgentState) -> AgentState:
    # If host is down, stop immediately as per architecture rules.
    if not state.get("host_alive", False):
        return {
            "next_action": NextAction(
                tool_name="host_discovery",
                reason="Host is down, stopping scan sequence.",
                done=True,
            ),
            "recursion_count": state["recursion_count"] + 1,
        }

    # Latest result is primary decision context.
    latest_result = state["scan_results"][-1]
    # Full history prevents repeated same-signature calls.
    history = state.get("scan_history", [])
    # Load system skill prompt from file/fallback.
    skill_md = load_skill_md()

    # Compose user message for decision model.
    user_prompt = f"""
Current scan results:
{latest_result.model_dump_json(indent=2)}

Scans already completed (do not repeat):
{json.dumps(history, indent=2)}

Root available for SYN scan: {state.get("root_available", False)}
Recursion count: {state['recursion_count']} / {RECURSION_LIMIT}

Decide the next action. Follow the rules in your system prompt exactly.
"""
    # Invoke decision model with system+user messages.
    result: NextAction = decision_llm.invoke(
        [
            {"role": "system", "content": skill_md},
            {"role": "user", "content": user_prompt},
        ]
    )
    # Save action and increment recursion counter.
    return {
        "next_action": result,
        "recursion_count": state["recursion_count"] + 1,
    }


# Report node aggregates all results into final structured report.
def report_node(state: AgentState) -> AgentState:
    # Serialize all results for final synthesis prompt.
    all_results = [result.model_dump() for result in state.get("scan_results", [])]
    # Prompt forces heuristic wording and output schema.
    prompt = f"""
Generate final report from all scan results:
{json.dumps(all_results, indent=2)}

Rules:
- vulnerabilities must remain heuristic, never claim confirmed CVE.
- Prefix every vulnerability finding with \"Potential:\".
- Keep recommendations practical and short.

Return only valid FinalOutput JSON.
"""
    # Invoke report model.
    final: FinalOutput = report_llm.invoke(prompt)
    # Enforce required vulnerability prefix defensively.
    final.vulnerabilities = [
        finding if finding.startswith("Potential:") else f"Potential: {finding}"
        for finding in final.vulnerabilities
    ]
    # Return final structured report to state.
    return {"final_output": final}


# Conditional edge logic for continuing loop or generating report.
def should_continue(state: AgentState) -> str:
    # Stop when recursion limit is reached.
    if state["recursion_count"] >= RECURSION_LIMIT:
        return "report"
    # Stop when decision model explicitly marks done.
    action = state.get("next_action")
    if action and action.done:
        return "report"
    # Otherwise continue loop with next tool execution.
    return "tool"


# Build and compile LangGraph pipeline.
def build_graph():
    # Initialize typed state graph.
    builder = StateGraph(AgentState)
    # Register all nodes.
    builder.add_node("validator", validator_node)
    builder.add_node("tool_executor", tool_executor_node)
    builder.add_node("analyzer_llm", analyzer_llm_node)
    builder.add_node("decision_llm", decision_llm_node)
    builder.add_node("report", report_node)

    # Set graph entry node.
    builder.set_entry_point("validator")
    # Wire mandatory path for first pass.
    builder.add_edge("validator", "tool_executor")
    builder.add_edge("tool_executor", "analyzer_llm")
    builder.add_edge("analyzer_llm", "decision_llm")
    # Add loop or report branch from decision node.
    builder.add_conditional_edges(
        "decision_llm",
        should_continue,
        {
            "tool": "tool_executor",
            "report": "report",
        },
    )
    # Mark report as terminal node.
    builder.add_edge("report", END)

    # Compile graph with in-memory checkpoint backend.
    return builder.compile(checkpointer=MemorySaver())


# Public runner for programmatic invocation.
def run_agent(target: str, thread_id: str = "scan-thread") -> dict:
    # Build graph runtime object.
    graph = build_graph()
    # Prepare initial state payload.
    initial_state: AgentState = {
        "target": target,
        "host_alive": False,
        "root_available": False,
        "scan_results": [],
        "scan_history": [],
        "next_action": None,
        "recursion_count": 0,
        "final_output": None,
        "last_raw_output": {},
        "last_tool_name": "",
        "last_tool_signature": "",
    }

    # Execute graph with explicit thread and recursion safety configs.
    final_state = graph.invoke(
        initial_state,
        config={
            "configurable": {"thread_id": thread_id},
            # Graph recursion_limit counts node traversals, not decision iterations.
            # One scan cycle touches ~3 nodes (tool -> analyzer -> decision) + validator/report.
            # Keep a tight but safe headroom to avoid GraphRecursionError.
            "recursion_limit": (RECURSION_LIMIT * 3) + 6,
        },
    )
    # Return full final state for caller flexibility.
    return final_state


# Convert raw scan_history entries into readable structured history.
def build_tool_history(history: list[str]) -> list[dict]:
    # Final list returned to CLI output.
    parsed_history: list[dict] = []
    # Preserve execution order as captured in state.
    for index, item in enumerate(history, start=1):
        # Each item format: <signature>::<tool_call_id>
        if "::" not in item:
            parsed_history.append({
                "step": index,
                "raw": item,
            })
            continue

        # Split into signature and generated call id.
        signature, call_id = item.split("::", 1)
        # Signature format starts with tool_name then key=value parts.
        parts = signature.split("|")
        tool_name = parts[0] if parts else "unknown"

        # Build details map from signature extras.
        details: dict[str, str] = {}
        for segment in parts[1:]:
            if "=" in segment:
                key, value = segment.split("=", 1)
                details[key] = value

        parsed_history.append(
            {
                "step": index,
                "tool_name": tool_name,
                "tool_call_id": call_id,
                "details": details,
                "raw": item,
            }
        )

    return parsed_history


# CLI entrypoint.
def main() -> None:
    # Create argument parser for user input.
    parser = argparse.ArgumentParser(description="AI-powered nmap scanning agent")
    # Positional target argument.
    parser.add_argument("target", help="Target URL/IP/domain")
    # Optional thread-id for checkpoint grouping.
    parser.add_argument(
        "--thread-id",
        default="scan-thread",
        help="LangGraph thread id for checkpointing",
    )
    # Optional switch to print tool history together with report output.
    parser.add_argument(
        "--with-history",
        action="store_true",
        help="Include executed tool history in final JSON output",
    )
    # Parse CLI args.
    args = parser.parse_args()

    # Run the agent pipeline.
    final_state = run_agent(args.target, thread_id=args.thread_id)
    # Pull final structured output if available.
    output = final_state.get("final_output")

    # If requested, print final output plus readable tool history in one JSON.
    if args.with_history:
        if isinstance(output, FinalOutput):
            output_payload = output.model_dump()
        elif output:
            output_payload = output
        else:
            output_payload = None

        tool_history_raw = final_state.get("scan_history", [])
        print(
            json.dumps(
                {
                    "final_output": output_payload,
                    "tool_history": build_tool_history(tool_history_raw),
                    "tool_history_raw": tool_history_raw,
                },
                indent=2,
                default=str,
            )
        )
        return

    # Print pretty JSON from Pydantic model.
    if isinstance(output, FinalOutput):
        print(output.model_dump_json(indent=2))
    # Print generic JSON if output already dict-like.
    elif output:
        print(json.dumps(output, indent=2))
    # Fallback: print whole state for debugging.
    else:
        print(json.dumps(final_state, default=str, indent=2))


# Run CLI only when executed as script.
if __name__ == "__main__":
    main()
