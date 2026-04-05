# AI-Powered Website Scanning Agent

A LangGraph-based autonomous scanning agent that runs safe, structured Nmap workflows and generates a security report.

## Project Summary

This project takes a target (domain/IP), validates scope, executes Nmap scans through fixed tool wrappers, analyzes scan output with LLMs, decides next actions in a controlled loop, and returns a final security report.

Core design goals:
- Safe scanning flow with scope guardrails.
- No raw Nmap text sent to LLMs.
- Structured outputs using Pydantic models.
- Loop protection with decision limits and graph recursion limits.

## Architecture Picture

```mermaid
flowchart TD
    A[Input: target] --> B[Validator Node]
    B --> C[Tool Executor]
    C --> D[Analyzer LLM]
    D --> E[Decision LLM]
    E -->|done=false| C
    E -->|done=true| F[Report Node]
    F --> G[Final JSON Output]
```

## Tool Pipeline Picture

```mermaid
sequenceDiagram
    participant U as User
    participant G as LangGraph
    participant T as Tools (Nmap)
    participant A as Analyzer LLM (gpt-4o-mini)
    participant D as Decision LLM (gpt-4o)

    U->>G: Run agent(target)
    G->>G: Validate target + ALLOWED_SCOPE
    G->>T: host_discovery
    T-->>G: parsed XML dict
    G->>A: extract open/filtered/closed
    A-->>G: ScanResult
    G->>D: decide next action
    D-->>G: NextAction
    alt done=false
        G->>T: next tool call
    else done=true
        G->>G: Generate final report
    end
```

## Repository Structure

```text
.
├── scanning_agent.py      # Main orchestrator (LangGraph nodes + CLI)
├── tools.py               # Nmap tool wrappers and XML parsing
├── skill.md               # Decision policy prompt (runtime-loaded)
├── requirements.txt       # Python dependencies
├── .env.example           # Safe env template
├── .gitignore             # Secret/local file exclusions
└── README.md
```

## How It Works

1. Validator checks input format and `ALLOWED_SCOPE`.
2. First scan is always `host_discovery`.
3. Tool output is parsed from XML into a dict.
4. Analyzer LLM creates structured `ScanResult`.
5. Decision LLM chooses next tool (`NextAction`).
6. Loop continues until done or loop safety stops.
7. Report node returns `FinalOutput` JSON.

## Safety and Control

- Scope control via `ALLOWED_SCOPE`.
- External strategy policy in `skill.md`.
- Tool history guard prevents repeated same-signature calls.
- Business decision loop cap: `RECURSION_LIMIT = 8`.
- Graph traversal cap (LangGraph engine): computed separately in code.
- NSE results are treated as heuristic (`Potential:` prefix).

## Requirements

- Python 3.11+
- Nmap installed on system
- OpenAI API key

Install Nmap on macOS:

```bash
brew install nmap
```

## Setup

1. Create and activate virtual environment.

```bash
python3 -m venv venv
source venv/bin/activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Create `.env` from template.

```bash
cp .env.example .env
```

4. Fill `.env` values.

```dotenv
OPENAI_API_KEY=your_openai_api_key_here
ALLOWED_SCOPE=scanme.nmap.org
```

## Run

Standard run:

```bash
./venv/bin/python scanning_agent.py scanme.nmap.org --thread-id legal-test-1
```

Run with tool history in output:

```bash
./venv/bin/python scanning_agent.py scanme.nmap.org --thread-id legal-test-1 --with-history
```

## Example Output (Simplified)

```json
{
  "final_output": {
    "open_ports": [],
    "firewall_summary": "...",
    "vulnerabilities": ["Potential: ..."],
    "recommendations": ["..."]
  },
  "tool_history": [
    {
      "step": 1,
      "tool_name": "host_discovery",
      "tool_call_id": "1d75fb92",
      "details": {"ports": "-"}
    }
  ]
}
```

## Environment Variables

Required:
- `OPENAI_API_KEY`
- `ALLOWED_SCOPE`

Optional:
- `OPENAI_BASE_URL`
- `OPENAI_ORG_ID`
- `OPENAI_PROJECT`

## Legal and Ethical Use

Use this project only on assets you own or are explicitly authorized to test.

Recommended legal target for testing:
- `scanme.nmap.org`

## Troubleshooting

`Target is out of allowed scope`:
- Add target/domain to `ALLOWED_SCOPE` in `.env`.

`GraphRecursionError`:
- This project already sets an engine traversal cap.
- If you change node flow significantly, tune recursion config in `run_agent`.

No useful ports in report:
- Target/network may be filtering scans.
- Verify with direct Nmap command and compare behavior.

## Push to GitHub Safely

Already configured:
- `.env` ignored by `.gitignore`
- `.env.example` included for sharing config template

Before pushing, make sure no real secrets are in tracked files.
