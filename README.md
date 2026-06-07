# MIT AI System Architecture LLMs PharmaTeam Migration

Agents SDK migration of an OpenAI Agent Builder pharmacovigilance workflow.

The original Agent Builder graph is represented as plain Python code in `agent_sdk_workflow.py`. The workflow keeps the exported agents, prompts, structured outputs, retrieval tools, MCP email tool configuration, guardrails, routing classifier, HITL approval points, and command-line runner.

## What is included

- `agent_sdk_workflow.py`: migrated Agents SDK workflow.
- `requirements.txt`: Python dependencies for the migration.
- `.env.example`: sanitized environment variable template.
- `.gitignore`: excludes local secrets and Python cache files.

## Workflow shape

1. Input security guardrails.
2. Agent 1: intake and normalization.
3. Agent 2: classifier and triage.
4. Classifier route:
   - Pharmacovigilance
   - Product information
   - Claims and returns
5. Branch-specific agents and retrieval tools.
6. Optional HITL approval and email escalation.
7. Output guardrails.

## Setup

Create and activate a Python virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create a local `.env` file from `.env.example` and fill in your own secrets:

```powershell
Copy-Item .env.example .env
```

Required values:

- `OPENAI_API_KEY`
- `PRODUCT_INFO_VECTOR_STORE_ID`
- `CLAIMS_RETURNS_VECTOR_STORE_ID`
- `PV_GUIDANCE_VECTOR_STORE_ID`
- `MAKE_MCP_SERVER_URL`
- `MAKE_MCP_AUTHORIZATION`
- `MAKE_MCP_EMAIL_TOOL`

## Execution modes

The workflow can run in three terminal modes. Choose the mode based on how much conversation state you need to preserve.

### 1. One-shot mode

Use this for a single independent case. Each command starts a new workflow run with no previous conversation memory.

```powershell
.\.venv\Scripts\python.exe agent_sdk_workflow.py "Patient reports rash after taking GlucoStabil. Email: patient@example.com"
```

Best for:

- smoke tests
- isolated customer messages
- cases where all required information is already in one message

Limitation: if you run a second command with additional patient information, the workflow will not remember the first command unless you use `--history-file`.

### 2. Interactive chat mode

Use this when the patient or operator adds information step by step in the same terminal session.

```powershell
.\.venv\Scripts\python.exe agent_sdk_workflow.py --chat
```

The script keeps an in-memory transcript while the process is open. Type `exit` or `quit` to end the chat.

Best for:

- follow-up interviews
- adding missing pharmacovigilance information interactively
- local debugging of multi-turn behavior

Limitation: memory is lost when the terminal process exits unless you also use `--history-file`.

### 3. Persistent transcript mode

Use `--history-file` when you want memory to survive terminal restarts or separate one-shot commands.

```powershell
.\.venv\Scripts\python.exe agent_sdk_workflow.py --chat --history-file history.json
```

You can also use it in one-shot mode:

```powershell
.\.venv\Scripts\python.exe agent_sdk_workflow.py "Initial patient message" --history-file history.json
.\.venv\Scripts\python.exe agent_sdk_workflow.py "Additional patient information" --history-file history.json
```

Best for:

- continuing a case after closing the terminal
- preserving a local audit transcript
- testing how the workflow behaves with accumulated context

The transcript file is local JSON and is ignored by `.gitignore` when named like `history.json`, `history-*.json`, or `*.history.json`.

## HITL approval modes

By default, the CLI asks for operator approval before HITL escalation. To force approval or rejection:

```powershell
.\.venv\Scripts\python.exe agent_sdk_workflow.py "message" --auto-approve
.\.venv\Scripts\python.exe agent_sdk_workflow.py "message" --no-auto-approve
```

These flags also work with chat and persistent transcript modes:

```powershell
.\.venv\Scripts\python.exe agent_sdk_workflow.py --chat --history-file history.json --no-auto-approve
```

## Secret handling

Do not commit `.env` or `demo.env`. Both are ignored by `.gitignore`.

## Notes

This migration does not depend on an Agent Builder `workflow_id`. The workflow is executed directly through Agents SDK code.
