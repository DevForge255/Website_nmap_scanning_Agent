"""Tool layer for the AI-powered nmap scanning agent.

This file intentionally contains all scan tool functions so the main agent file
stays focused on orchestration logic.
"""

from __future__ import annotations

# We use OS utilities for PATH lookup and executable permission checks.
import os
# We use subprocess to run the nmap CLI with fixed arguments.
import subprocess
# We parse XML output deterministically in Python, not with LLM parsing.
import xml.etree.ElementTree as ET
# Path helps us build candidate executable paths cleanly.
from pathlib import Path
# Optional typing is used for optional ports argument.
from typing import Optional

# LangChain @tool decorator exposes functions as tool objects for agent use.
from langchain_core.tools import tool


# This helper checks if a binary exists in PATH and is executable.
def shutil_which(binary: str) -> Optional[str]:
    # Iterate through every PATH directory provided by the shell environment.
    for path_part in os.environ.get("PATH", "").split(os.pathsep):
        # Build the full candidate path for the binary in this directory.
        candidate = Path(path_part) / binary
        # Return path if file exists and has execute permission.
        if candidate.exists() and os.access(candidate, os.X_OK):
            return str(candidate)
    # Return None when binary is unavailable.
    return None


# This helper runs nmap and always forces XML output to stdout.
def _run_nmap_xml(target: str, args: list[str], ports: Optional[str] = None) -> str:
    # Hard-fail early if nmap is not installed.
    if not shutil_which("nmap"):
        raise RuntimeError(
            "nmap binary not found in PATH. Install nmap first (macOS: brew install nmap)."
        )

    # Start command with target and XML output directed to stdout.
    cmd = ["nmap", target, "-oX", "-"]
    # Add fixed/derived port selection only when provided.
    if ports:
        cmd.extend(["-p", ports])
    # Append scan-mode arguments decided by the selected tool.
    cmd.extend(args)

    # Execute command and capture output for deterministic parsing.
    completed = subprocess.run(
        cmd,
        check=False,
        text=True,
        capture_output=True,
    )
    # Raise explicit error if nmap exits with non-zero code.
    if completed.returncode != 0:
        # Keep stderr trimmed for cleaner error messages.
        stderr = completed.stderr.strip()
        raise RuntimeError(f"nmap failed ({completed.returncode}): {stderr}")
    # Return raw XML output string.
    return completed.stdout


# This parser converts nmap XML into normalized dict for LLM consumption.
def parse_xml_output(xml_string: str) -> dict:
    # Parse XML string into root element.
    root = ET.fromstring(xml_string)
    # Initialize predictable result keys, even when data is missing.
    result: dict = {
        "status": "unknown",
        "host": "",
        "ports": [],
        "scripts": [],
    }

    # Nmap XML can include multiple hosts; this agent processes first host entry.
    host = root.find("host")
    # Return default structure if no host element is found.
    if host is None:
        return result

    # Read target address if available.
    addr = host.find("address")
    if addr is not None:
        result["host"] = addr.get("addr", "")

    # Read host up/down status.
    status = host.find("status")
    if status is not None:
        result["status"] = status.get("state", "unknown")

    # Read all scanned ports.
    ports_el = host.find("ports")
    if ports_el is None:
        return result

    # Iterate through each port block.
    for port in ports_el.findall("port"):
        # Extract state and service nodes for this port.
        state_el = port.find("state")
        service_el = port.find("service")
        # Convert port id to int for consistent downstream model parsing.
        port_id = int(port.get("portid", "0"))

        # Build normalized per-port item.
        port_item = {
            "port": port_id,
            "state": state_el.get("state", "unknown") if state_el is not None else "unknown",
            "service": service_el.get("name", "") if service_el is not None else "",
            "version": service_el.get("version", "") if service_el is not None else "",
        }
        # Append this port to result list.
        result["ports"].append(port_item)

        # Capture script outputs (NSE) under this port if present.
        for script in port.findall("script"):
            result["scripts"].append(
                {
                    "port": port_id,
                    "script": script.get("id", ""),
                    "output": script.get("output", ""),
                }
            )

    # Return fully parsed dictionary.
    return result


@tool
def host_discovery(target: str) -> dict:
    """USE WHEN: Always first scan. FIXED ARGS: -sn + -oX."""
    xml_out = _run_nmap_xml(target, args=["-sn"])
    return parse_xml_output(xml_out)


@tool
def syn_scan(target: str, ports: str = "1-1024") -> dict:
    """USE WHEN: root available. FIXED ARGS: -sS -T4 + -oX."""
    xml_out = _run_nmap_xml(target, ports=ports, args=["-sS", "-T4"])
    return parse_xml_output(xml_out)


@tool
def tcp_connect_scan(target: str, ports: str = "1-1024") -> dict:
    """USE WHEN: no root for SYN. FIXED ARGS: -sT + -oX."""
    xml_out = _run_nmap_xml(target, ports=ports, args=["-sT"])
    return parse_xml_output(xml_out)


@tool
def ack_scan(target: str, ports: str) -> dict:
    """USE WHEN: many filtered ports. FIXED ARGS: -sA + -oX."""
    xml_out = _run_nmap_xml(target, ports=ports, args=["-sA"])
    return parse_xml_output(xml_out)


@tool
def version_scan(target: str, ports: str) -> dict:
    """USE WHEN: open ports found. FIXED ARGS: -sV --version-intensity 5 + -oX."""
    xml_out = _run_nmap_xml(target, ports=ports, args=["-sV", "--version-intensity", "5"])
    return parse_xml_output(xml_out)


@tool
def nse_scan(target: str, ports: str, scripts: str = "vuln") -> dict:
    """USE WHEN: services identified. FIXED ARGS: --script=<scripts> + -oX."""
    xml_out = _run_nmap_xml(target, ports=ports, args=[f"--script={scripts}"])
    return parse_xml_output(xml_out)


@tool
def udp_scan(target: str, ports: str = "53,67,68,69,123,161,500") -> dict:
    """USE WHEN: TCP closed/filtered. FIXED ARGS: -sU + -oX."""
    xml_out = _run_nmap_xml(target, ports=ports, args=["-sU"])
    return parse_xml_output(xml_out)
