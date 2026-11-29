# VAULT

Adaptive Image Steganography and Secure Data Hiding.

VAULT is a modular system for hiding encrypted payloads inside images using adaptive steganography techniques, paired with a web interface for encoding, decoding, and inspecting steganographic outputs.

## Technology Stack

- **Backend**: Python, FastAPI
- **Frontend**: React, Vite, TypeScript
- **Python Tooling**: Standard `venv` + `pip`

## Project Structure

```text
VAULT/
├── docs/                  # Architecture and development documentation
├── backend/               # Independent Python + FastAPI backend
│   ├── vault/             # Application package (API, services, core modules)
│   └── tests/             # Unit and integration tests
└── frontend/              # Independent React + Vite + TypeScript frontend
```

## Setup Instructions

### Prerequisites

- Python 3.11+
- Node.js 20+ and npm

### Backend Setup

```bash
cd backend
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell)**:
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **macOS / Linux**:
  ```bash
  source .venv/bin/activate
  ```

Install dependencies and run the development server:

```bash
pip install -e ".[dev]"
cp .env.example .env
uvicorn vault.main:app --reload
```

Run backend tests:

```bash
pytest
```

### Frontend Setup

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

## Documentation

- [Architecture Overview](docs/architecture.md)
- [Development Guide](docs/development.md)
