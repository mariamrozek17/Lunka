"""FastAPI application factory, lifespan ModelRegistry, and disclaimer middleware."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import asynccontextmanager
from uuid import uuid4

import starlette.formparsers as formparsers
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import Response

from backend.app.api.v1.router import api_v1_router
from backend.app.core.config import Settings, get_settings
from backend.app.core.constants import (
    DISCLAIMER_HEADER_NAME,
    DISCLAIMER_HEADER_VALUE,
    SERVICE_VERSION,
)
from backend.app.core.errors import build_error_response, register_exception_handlers
from backend.app.core.logging import configure_logging
from backend.app.services.model_registry import ModelRegistry


def create_app(
    *,
    settings: Settings | None = None,
    registry_factory: Callable[[Settings], ModelRegistry] | None = None,
) -> FastAPI:
    """Construct the FastAPI application with lifespan singleton ModelRegistry."""
    configure_logging()
    effective_settings = settings or get_settings()

    # Privacy guarantee: Starlette defaults MultiPartParser.spool_max_size to 1 MiB, which
    # writes larger uploads to temp files on disk. Raise it above max_upload_bytes + multipart
    # overhead so uploaded radiographs remain strictly in memory and never touch disk.
    formparsers.MultiPartParser.spool_max_size = (
        effective_settings.max_upload_bytes + 2 * 1024 * 1024
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        factory = registry_factory or ModelRegistry.from_artifacts
        registry = factory(effective_settings)
        app_instance.state.settings = effective_settings
        app_instance.state.registry = registry
        try:
            yield
        finally:
            registry.shutdown()

    application = FastAPI(
        title="Lunka Chest X-Ray Research & Explainability API",
        version=SERVICE_VERSION,
        description=(
            "Experimental neural network inference and Grad-CAM++ explainability service "
            "for chest radiographs. Strictly for research and educational use only."
        ),
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=effective_settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[DISCLAIMER_HEADER_NAME],
    )

    max_content_length = effective_settings.max_upload_bytes + 1024 * 1024

    @application.middleware("http")
    async def safety_and_upload_middleware(request: Request, call_next) -> Response:
        if request.url.path == "/api/v1/analyze":
            raw_len = request.headers.get("content-length")
            if raw_len is not None:
                try:
                    content_length = int(raw_len)
                except ValueError:
                    content_length = 0
                if content_length > max_content_length:
                    req_id = getattr(request.state, "request_id", None) or f"req_{uuid4().hex[:12]}"
                    return build_error_response(
                        status_code=413,
                        code="FILE_SIZE_EXCEEDED",
                        message=(
                            f"Request payload exceeds the {effective_settings.max_upload_mb} MB "
                            "upload limit."
                        ),
                        request_id=req_id,
                        details={"max_bytes": effective_settings.max_upload_bytes},
                    )

        response = await call_next(request)
        if request.url.path.startswith("/api/v1"):
            response.headers[DISCLAIMER_HEADER_NAME] = DISCLAIMER_HEADER_VALUE
        return response

    register_exception_handlers(application)
    application.include_router(api_v1_router)
    return application


app = create_app()
