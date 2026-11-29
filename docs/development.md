# Development Guide

## Environment Setup

1. **Backend**: Create and activate a virtual environment inside `backend/`, install editable dependencies with `pip install -e ".[dev]"`, and copy `backend/.env.example` to `backend/.env`.
2. **Frontend**: Install packages inside `frontend/` with `npm install` and copy `frontend/.env.example` to `frontend/.env`.

## Running Locally

- **Backend API**: From `backend/`, run `uvicorn vault.main:app --reload` (default: `http://localhost:8000`, interactive docs at `/docs`).
- **Frontend App**: From `frontend/`, run `npm run dev` (default: `http://localhost:5173`).

## Testing

- **Backend tests**: From `backend/`, run `pytest`.
  - `backend/tests/unit/`: Fast, isolated unit tests for core modules.
  - `backend/tests/integration/`: API and end-to-end pipeline tests.
