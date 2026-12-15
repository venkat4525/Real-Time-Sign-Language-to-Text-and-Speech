"""
FastAPI application entry point.
Re-exports the application from app.main.
"""

from app.main import app

__all__ = ["app"]
