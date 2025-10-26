# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

This repository contains TWO separate DeepSeek-OCR projects:

1. **Standalone Scripts** (this directory) - Direct Python usage
2. **Web Application** (`../ocr-app/`) - Full-stack Dockerized web app

## Docker Compose Commands

**IMPORTANT**: Always use `docker compose` (two words) instead of `docker-compose` (hyphenated) in WSL environments.

### Web Application Commands

```bash
# Navigate to web app
cd ../ocr-app

# Start (one command)
./start.sh

# Or manually
docker compose up -d              # Start containers
docker compose up --build -d      # Rebuild and start
docker compose down               # Stop containers
docker compose restart            # Restart all services
docker compose restart backend    # Restart specific service
docker compose logs -f backend    # View backend logs
docker compose ps                 # Check container status
```

**URLs:**
- Web Interface: http://localhost:3333
- Backend API: http://localhost:8888
- API Docs: http://localhost:8888/docs

### Standalone Script Usage

```bash
python3 demo.py                   # Interactive demo
python3 test_deepseek_ocr.py      # Run tests
```

## Architecture: Web Application

### Multi-Container Setup

```
Browser (Port 3333) ← → Next.js Frontend ← → FastAPI Backend (Port 8888)
                                                    ↓
                                            Background Worker
                                                    ↓
                                            DeepSeek-OCR Model (GPU)
```

### Key Components

**Backend (`/ocr-app/backend/`):**
- `main.py` - FastAPI routes, SSE endpoints, file upload handling
- `worker.py` - Background job processor with async event emission
- `ocr_service.py` - DeepSeek-OCR wrapper with PDF support
- `database.py` - SQLite async operations for job queue

**Frontend (`/ocr-app/frontend/`):**
- `app/page.tsx` - Main UI with upload and result viewer
- `components/upload-zone.tsx` - Drag-and-drop file upload
- `components/job-status.tsx` - SSE client for real-time progress
- `components/result-viewer.tsx` - Result display with copy/download

### Critical Architecture Details

**PDF Processing Flow:**
1. `ocr_service.py::process_file()` detects file type
2. For PDFs: `pdf_to_images()` converts each page to 300 DPI PNG using PyMuPDF
3. Each page processed separately via `process_pdf()`
4. Results combined with page markers and separators
5. Progress callbacks emit SSE events during processing

**Job Queue System:**
- SQLite database (`/app/data/jobs.db`) tracks all jobs
- Worker polls for pending jobs every 2 seconds
- SSE events emitted via `job_events` dictionary in `worker.py`
- Events include: status, progress, complete, error

**Real-time Updates:**
- Backend uses `sse-starlette` for Server-Sent Events
- Frontend `EventSource` API connects to `/api/jobs/{id}/stream`
- Progress updates sent during PDF page processing (5%, 10-90%, 100%)

## Common Development Tasks

### Modifying Backend Code

After editing Python files in `/ocr-app/backend/`:
```bash
cd ../ocr-app
docker compose up --build -d backend
docker compose logs -f backend    # Watch initialization
```

Backend takes ~20-30 seconds to load the OCR model on startup.

### Modifying Frontend Code

After editing TypeScript/React files in `/ocr-app/frontend/`:
```bash
cd ../ocr-app
docker compose up --build -d frontend
```

Frontend builds use Next.js standalone mode with multi-stage Docker builds.

### Adding Python Dependencies

1. Edit `/ocr-app/backend/requirements.txt`
2. Rebuild: `docker compose up --build -d backend`

### Adding Frontend Dependencies

1. Edit `/ocr-app/frontend/package.json`
2. Rebuild: `docker compose up --build -d frontend`

## DeepSeek-OCR Model Configuration

**Model Details:**
- Name: `deepseek-ai/DeepSeek-OCR`
- Size: 3B parameters, ~6GB download
- Attention: Uses `eager` mode (flash-attn not required)
- GPU: Runs on CUDA-enabled NVIDIA GPUs

**Resolution Modes:**
```python
# Recommended configuration (Gundam mode)
base_size = 1024
image_size = 640
crop_mode = True

# Alternative modes
# Tiny:  base_size=512,  image_size=512,  crop_mode=False  (64 tokens)
# Small: base_size=640,  image_size=640,  crop_mode=False  (100 tokens)
# Base:  base_size=1024, image_size=1024, crop_mode=False  (256 tokens)
# Large: base_size=1280, image_size=1280, crop_mode=False  (400 tokens)
```

**Common Prompts:**
```python
"<image>\nFree OCR."                                      # Basic text extraction
"<image>\n<|grounding|>Convert the document to markdown." # Markdown with structure
"<image>\nParse the figure."                              # Charts/diagrams
```

## File Processing

**Supported Formats:**
- Images: PNG, JPG, JPEG, TIFF
- Documents: PDF (multi-page support)

**PDF Processing:**
- Each page converted to 300 DPI image via PyMuPDF (fitz)
- Pages processed sequentially (~20-30 seconds per page)
- Results combined with page headers: `# Page 1`, `# Page 2`, etc.
- Page separator: `---`

**Processing Times:**
- Single image: 30-60 seconds
- 7-page PDF: ~2-4 minutes total
- GPU memory: 5-8GB VRAM during processing

## Data Persistence

**Docker Volumes:**
- `/ocr-app/data/uploads/` - Uploaded files
- `/ocr-app/data/results/` - OCR output per job
- `/ocr-app/data/jobs.db` - SQLite job queue
- `~/.cache/huggingface/` - Model cache (shared with host)

## Environment Variables

Edit `/ocr-app/.env`:
```env
CUDA_VISIBLE_DEVICES=0                       # GPU device ID
DATABASE_PATH=/app/data/jobs.db
UPLOAD_DIR=/app/data/uploads
RESULTS_DIR=/app/data/results
NEXT_PUBLIC_API_URL=http://localhost:8888   # Frontend → Backend URL
```

## Troubleshooting

**Container won't start:**
```bash
docker compose logs backend  # Check for Python errors
nvidia-smi                   # Verify GPU is accessible
```

**GPU not detected in container:**
```bash
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
# If fails, install NVIDIA Container Toolkit
```

**Port conflicts:**
```bash
sudo lsof -i :3333  # Check frontend port
sudo lsof -i :8888  # Check backend port
```

**Model download fails:**
```bash
rm -rf ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-OCR
docker compose restart backend
```

**PDF processing stuck at "Loading model...":**
- This is normal behavior - model loads once on startup
- Check logs for actual processing: `docker compose logs -f backend`
- Progress updates now report per-page status

## Performance Optimization

**GPU Memory:**
- RTX 4090 recommended (24GB VRAM)
- Model uses 5-8GB during inference
- Reduce resolution if OOM: `base_size=640, crop_mode=False`

**Throughput:**
- Sequential processing: ~60-120 documents/hour
- Batch processing: Load model once, process multiple files

## Important Implementation Notes

1. **Worker runs in same process as FastAPI** - Background loop started via `@app.on_event("startup")`

2. **PDF support requires PyMuPDF** - Listed as `pymupdf==1.24.0` in requirements.txt

3. **Progress callbacks** - Pass `progress_callback` parameter to `process_file()` for SSE updates

4. **SSE event system** - Events stored in `worker.job_events` dict, cleaned to last 100 events per job

5. **Docker build caching** - Python deps cached in layer 7, code copied in layer 8 for fast rebuilds

## Testing

**Web App:**
1. Upload test images from the `samples/` directory
2. Monitor SSE events in browser DevTools → Network → EventStream
3. Check backend logs: `docker compose logs -f backend`

**Standalone:**
```bash
python3 test_deepseek_ocr.py  # Full test suite
python3 demo.py               # Interactive testing
```

Sample images available in `samples/` directory.
