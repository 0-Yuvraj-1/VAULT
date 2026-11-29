# VAULT Architecture

## Overview

VAULT is structured as two independent applications—a Python/FastAPI backend and a React/Vite/TypeScript frontend—communicating over HTTP.

## High-Level Components

### Backend (`backend/vault/`)

- **`api/`**: HTTP routing, request/response schemas, and input validation.
- **`services/`**: Application workflows that coordinate core modules for encoding and decoding operations.
- **`core/crypto/`**: Key derivation, authenticated encryption, and payload framing.
- **`core/imaging/`**: Image loading, format validation, pixel/channel extraction, and quality/capacity metrics.
- **`core/steganography/`**: Steganography embedding and extraction algorithms (e.g., LSB, adaptive methods).

### Frontend (`frontend/src/`)

- **`api/`**: Typed HTTP client for communicating with the FastAPI backend.
- **`components/`**: Modular UI components for image upload, configuration, encoding/decoding, and inspection.

## Design Principles

- **Separation of concerns**: HTTP transport, orchestration, cryptography, image I/O, and embedding algorithms remain decoupled.
- **Independent workspaces**: `backend/` and `frontend/` maintain separate dependency manifests, configurations, and build/test tooling.
- **Modularity without over-engineering**: Start with clean module boundaries and introduce abstractions only when multiple implementations require them.
