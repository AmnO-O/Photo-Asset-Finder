# Photo-Asset-Finder

Composed Image Retrieval (CIR) system with a two-stage Retrieve → Rerank pipeline.

## Project Structure

- `ml/`: Shared core modules for training and inference (`config.py`, `indexer.py`, `retriever.py`, `reranker.py`, `pipeline.py`).
- `training/`: Training and evaluation scripts (`datasets/`, `train_stage1.py`, `train_stage2.py`, `evaluate.py`, `requirements-train.txt`).
- `backend/`: FastAPI server.
- `frontend/`: Web UI.
- `checkpoints/`: Model weights (ignored by git).
