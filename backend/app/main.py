"""
FastAPI entrypoint.

Run locally:
    uvicorn app.main:app --reload --port 8000

Test:
    curl http://localhost:8000/health
"""
import fastapi
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.api.routes import router as api_router

app = fastapi.FastAPI(title="Codebase Intelligence Engine", version="0.1.0")

# Allow the React frontend (localhost during dev, Vercel domain in prod)
# to call this API from the browser.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this to your Vercel URL before going to prod
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "env": settings.ENV,
    }


app.include_router(api_router)


@app.get("/")
def root():
    return {"message": "Codebase Intelligence Engine API is running"}
