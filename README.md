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

## Run

```powershell
.\.venv\Scripts\python.exe agent_sdk_workflow.py "Patient reports rash after taking GlucoStabil. Email: patient@example.com"
```

## Conversation memory

Single-message execution starts a new workflow run. To keep memory while adding more information in the same terminal, use interactive chat mode:

```powershell
.\.venv\Scripts\python.exe agent_sdk_workflow.py --chat
```

To persist the transcript across terminal sessions, add `--history-file`:

```powershell
.\.venv\Scripts\python.exe agent_sdk_workflow.py --chat --history-file history.json
```

You can also use `--history-file` in one-shot mode:

```powershell
.\.venv\Scripts\python.exe agent_sdk_workflow.py "Initial patient message" --history-file history.json
.\.venv\Scripts\python.exe agent_sdk_workflow.py "Additional patient information" --history-file history.json
```

By default, the CLI asks for operator approval before HITL escalation. To force approval or rejection:

```powershell
.\.venv\Scripts\python.exe agent_sdk_workflow.py "message" --auto-approve
.\.venv\Scripts\python.exe agent_sdk_workflow.py "message" --no-auto-approve
```

## Secret handling

Do not commit `.env` or `demo.env`. Both are ignored by `.gitignore`.

## Notes

This migration does not depend on an Agent Builder `workflow_id`. The workflow is executed directly through Agents SDK code.
