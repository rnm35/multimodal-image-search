"""FastAPI app. Models and indexes are loaded once, in the lifespan handler; requests only
run inference and in-memory search. Uploaded images are decoded in memory and never
written to disk."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import threading
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from imgsearch.colours import COLOUR_NAMES
from imgsearch.config import Settings, make_encoders
from imgsearch.corpus import CorpusPaths
from imgsearch.images import ImageError, ImageLimits, load_image
from imgsearch.search import (
    DEFAULT_TEXT_WEIGHT,
    MAX_K,
    CorpusInconsistentError,
    SearchResult,
    SearchService,
    UnknownColourError,
)
from imgsearch.shards import ShardError, ShardService, make_transports

log = logging.getLogger("imgsearch.api")
STATIC_DIR = Path(__file__).parent / "static"
ServiceFactory = Callable[[Settings], SearchService]
Colour = Literal[
    "red",
    "orange",
    "yellow",
    "green",
    "cyan",
    "blue",
    "purple",
    "pink",
    "brown",
    "black",
    "grey",
    "white",
]
if set(Colour.__args__) != set(COLOUR_NAMES):  # keep the API enum in step with the library
    raise RuntimeError("API colour enum is out of date with imgsearch.colours")

K = Annotated[int, Query(ge=1, le=MAX_K)]
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody


class Hit(BaseModel):
    id: int
    score: float
    filename: str
    width: int
    height: int
    thumbnail_url: str
    caption: str | None
    colours: dict[str, float]
    author: str | None
    licence: str | None
    source_url: str | None


class SearchResponse(BaseModel):
    results: list[Hit]
    timings_ms: dict[str, float]


class Health(BaseModel):
    status: Literal["ok"]


class Ready(BaseModel):
    status: Literal["ready"]
    images: int
    image_encoder: str
    text_encoder: str
    index_versions: dict[str, str]
    shards: list[dict[str, Any]] | None = None


def default_service_factory(settings: Settings) -> SearchService:
    image_encoder, text_encoder = make_encoders(settings)
    return SearchService(
        CorpusPaths(settings.data_dir),
        image_encoder,
        text_encoder,
        live=settings.index_poll_seconds > 0,
        shards=make_transports(settings.shards, settings.shard_timeout_seconds) or None,
    )


def _wake_shards(service: SearchService) -> None:
    """Start cold shards loading while this service loads its model, not after."""
    try:
        service.check_shards()
    except Exception:
        log.exception("shards are not ready yet")


async def _watch_indexes(service: SearchService, seconds: float) -> None:
    """Switch to newly published index versions, checking every `seconds`."""
    while True:
        await asyncio.sleep(seconds)
        try:
            await asyncio.to_thread(service.reload)
        except CorpusInconsistentError as exc:
            log.warning("not switching index versions yet: %s", exc)
        except Exception:
            log.exception("index reload failed; still serving %s", service.versions)


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def _to_response(result: SearchResult, thumbs: str = "/thumbs") -> SearchResponse:
    return SearchResponse(
        results=[
            Hit(
                id=h.id,
                score=round(h.score, 6),
                filename=h.record.filename,
                width=h.record.width,
                height=h.record.height,
                thumbnail_url=f"{thumbs}/{h.id}.webp",
                caption=h.record.caption,
                colours=h.record.colours,
                author=h.record.author,
                licence=h.record.licence,
                source_url=h.record.source_url,
            )
            for h in result.hits
        ],
        timings_ms=result.timings_ms,
    )


def create_app(
    settings: Settings | None = None, service_factory: ServiceFactory = default_service_factory
) -> FastAPI:
    settings = settings or Settings()
    if settings.role == "shard":
        return create_shard_app(settings)
    limits = ImageLimits(max_bytes=settings.max_upload_bytes, max_pixels=settings.max_image_pixels)
    paths = CorpusPaths(settings.data_dir)
    thumbs = settings.thumbnail_base_url.rstrip("/")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        app.state.service = service_factory(settings)
        log.info("loaded %d images", len(app.state.service))
        if app.state.service.sharded:
            threading.Thread(target=_wake_shards, args=(app.state.service,), daemon=True).start()
        watcher = None
        if settings.index_poll_seconds > 0:
            watcher = asyncio.create_task(
                _watch_indexes(app.state.service, settings.index_poll_seconds)
            )
        yield
        if watcher is not None:
            watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watcher

    app = FastAPI(
        title="Multimodal Image Search",
        version="0.1.0",
        lifespan=lifespan,
        debug=False,
        responses={
            400: {"model": ErrorResponse},
            413: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
        },
    )
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )

    @app.middleware("http")
    async def request_id(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        incoming = request.headers.get("x-request-id", "")
        rid = incoming if _REQUEST_ID.match(incoming) else uuid.uuid4().hex
        request.state.request_id = rid
        response = await call_next(request)
        response.headers["x-request-id"] = rid
        return response

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed", 413: "too_large"}.get(
            exc.status_code, "http_error"
        )
        return _error(exc.status_code, code, str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors: list[dict[str, Any]] = list(exc.errors())
        first = errors[0] if errors else {}
        where = ".".join(str(p) for p in first.get("loc", ()))
        return _error(422, "validation_error", f"{where}: {first.get('msg', 'invalid request')}")

    @app.exception_handler(ImageError)
    async def image_error(_: Request, exc: ImageError) -> JSONResponse:
        status = 413 if exc.code == "too_large" else 400
        return _error(status, exc.code, str(exc))

    @app.exception_handler(UnknownColourError)
    async def colour_error(_: Request, exc: UnknownColourError) -> JSONResponse:
        return _error(400, "unknown_colour", str(exc))

    @app.exception_handler(ShardError)
    async def shard_error(request: Request, exc: ShardError) -> JSONResponse:
        log.error("shard error (request %s): %s", getattr(request.state, "request_id", "?"), exc)
        return _error(503, "shard_unavailable", "part of the index is unavailable; try again")

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        # Full details go to the log, never to the client.
        log.exception("unhandled error (request %s)", getattr(request.state, "request_id", "?"))
        return _error(500, "internal_error", "internal server error")

    def service(request: Request) -> SearchService:
        return request.app.state.service  # type: ignore[no-any-return]

    @app.get("/healthz")
    def healthz() -> Health:
        return Health(status="ok")

    @app.get("/readyz", response_model_exclude_none=True)
    def readyz(request: Request) -> Ready:
        svc = service(request)
        return Ready(
            status="ready",
            images=len(svc),
            image_encoder=svc.image_encoder.name,
            text_encoder=svc.text_encoder.name,
            index_versions=svc.versions,
            # Asks every shard, so a router is ready only when its shards are.
            shards=svc.check_shards() if svc.sharded else None,
        )

    @app.get("/api/v1/search/text")
    def search_text(
        request: Request,
        q: Annotated[str, Query(min_length=1, max_length=300)],
        k: K = 12,
        colour: Colour | None = None,
    ) -> SearchResponse:
        return _to_response(service(request).search_by_text(q.strip(), k=k, colour=colour), thumbs)

    @app.post("/api/v1/search/image")
    async def search_image(
        request: Request,
        image: Annotated[UploadFile, File()],
        k: Annotated[int, Form(ge=1, le=MAX_K)] = 12,
        colour: Annotated[Colour | None, Form()] = None,
    ) -> SearchResponse:
        # Read at most one byte past the limit, so an oversized upload is never held whole.
        data = await image.read(settings.max_upload_bytes + 1)
        decoded = load_image(data, limits)
        return _to_response(service(request).search_by_image(decoded, k=k, colour=colour), thumbs)

    @app.post("/api/v1/search/combined")
    async def search_combined(
        request: Request,
        image: Annotated[UploadFile, File()],
        q: Annotated[str, Form(min_length=1, max_length=300)],
        text_weight: Annotated[float, Form(ge=0, le=1)] = DEFAULT_TEXT_WEIGHT,
        k: Annotated[int, Form(ge=1, le=MAX_K)] = 12,
        colour: Annotated[Colour | None, Form()] = None,
    ) -> SearchResponse:
        data = await image.read(settings.max_upload_bytes + 1)
        decoded = load_image(data, limits)
        return _to_response(
            service(request).search_combined(
                decoded, q.strip(), k=k, colour=colour, text_weight=text_weight
            ),
            thumbs,
        )

    @app.get("/api/v1/search/colour")
    def search_colour(request: Request, colour: Colour, k: K = 12) -> SearchResponse:
        return _to_response(service(request).browse_colour(colour, k=k), thumbs)

    @app.get("/api/v1/images/{image_id}")
    def get_image(request: Request, image_id: int) -> Hit:
        record = service(request).store.get(image_id)
        if record is None:
            raise HTTPException(status_code=404, detail="image not found")
        return Hit(
            id=record.id,
            score=1.0,
            filename=record.filename,
            width=record.width,
            height=record.height,
            thumbnail_url=f"{thumbs}/{record.id}.webp",
            caption=record.caption,
            colours=record.colours,
            author=record.author,
            licence=record.licence,
            source_url=record.source_url,
        )

    @app.get("/thumbs/{image_id}.webp", include_in_schema=False)
    def thumbnail(image_id: int) -> FileResponse:
        path = paths.thumb(image_id)  # an int id can't escape the thumbs directory
        if not path.is_file():
            raise HTTPException(status_code=404, detail="thumbnail not found")
        return FileResponse(
            path, media_type="image/webp", headers={"cache-control": "public, max-age=86400"}
        )

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def create_shard_app(settings: Settings) -> FastAPI:
    """One part of a split index, for a router (see imgsearch.shards). Not public: on
    Lambda it has no function URL and only the router may invoke it."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        app.state.shard = ShardService(settings.data_dir, MAX_K)
        log.info("shard ready: %s", app.state.shard.info())
        yield

    app = FastAPI(
        title="Multimodal Image Search shard",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.get("/healthz")
    def healthz() -> Health:
        return Health(status="ok")

    @app.get("/readyz")
    def readyz(request: Request) -> dict[str, Any]:
        return request.app.state.shard.info()  # type: ignore[no-any-return]

    def handle(request: Request, body: Annotated[dict[str, Any], Body()]) -> dict[str, Any]:
        return request.app.state.shard.handle(body)  # type: ignore[no-any-return]

    # /events is where the Lambda Web Adapter delivers a direct (non-HTTP) invocation.
    app.post("/internal/v1/shard")(handle)
    app.post("/events")(handle)
    return app
