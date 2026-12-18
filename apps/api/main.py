"""FastAPI app. Models and indexes are loaded once, in the lifespan handler; requests only
run inference and in-memory search. Uploaded images are decoded in memory and never
written to disk."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import hmac
import json
import logging
import mimetypes
import re
import threading
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from imgsearch.agent import (
    MAX_REPLY_CHARS,
    MAX_TURNS,
    RESULTS,
    ConversationError,
    SearchAgent,
    Turn,
)
from imgsearch.budget import Budget, DynamoBudget, MemoryBudget
from imgsearch.caption import MAX_BEAMS, CaptionService, caption_client, pack_image
from imgsearch.categories import CATEGORIES as CATEGORY_PROMPTS
from imgsearch.categories import UnknownCategoryError
from imgsearch.colours import COLOUR_NAMES
from imgsearch.config import Settings, make_encoders
from imgsearch.corpus import CorpusPaths
from imgsearch.images import ImageError, ImageLimits, load_image
from imgsearch.metadata import ImageRecord
from imgsearch.rag import CollectionQA, local_photos, url_photos
from imgsearch.search import (
    DEFAULT_TEXT_WEIGHT,
    MAX_K,
    MAX_PAGE,
    SHARD_MAX_K,
    CorpusInconsistentError,
    GalleryPage,
    LabelsUnavailableError,
    SearchResult,
    SearchService,
    UnknownColourError,
)
from imgsearch.shards import ShardError, ShardService, Transport, make_transports
from imgsearch.understand import QueryUnderstander


class UnderstandingUnavailableError(ValueError):
    """Query understanding was asked for, but no model is configured."""


class UnderstandingSetupError(UnderstandingUnavailableError):
    """Query understanding is configured, but could not be set up (e.g. no API key)."""


class AgentUnavailableError(ValueError):
    """The search agent was asked for, but no model is configured."""


class AgentSetupError(AgentUnavailableError):
    """The search agent is configured, but could not be set up (e.g. no API key)."""


class AskUnavailableError(ValueError):
    """Questions about the collection were asked for, but no model is configured."""


class AskSetupError(AskUnavailableError):
    """Questions are configured, but the feature could not be set up (e.g. no API key)."""


log = logging.getLogger("imgsearch.api")


class LogFormatter(logging.Formatter):
    """Structured records (a JSON object as the message) go out as one JSON line with the
    level and logger added, so CloudWatch can query them and turn fields such as cost_usd
    into metrics (infra/spike/monitoring.tf); anything else as `LEVEL logger: message`."""

    def __init__(self) -> None:
        super().__init__("%(levelname)s %(name)s: %(message)s")

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        if message.startswith("{") and not record.exc_info:
            try:
                fields = json.loads(message)
            except ValueError:
                fields = None
            if isinstance(fields, dict):
                return json.dumps({"level": record.levelname, "logger": record.name, **fields})
        return super().format(record)


def _log_to_stderr() -> None:
    """Show this package's INFO records (uvicorn only configures its own loggers); on Lambda
    they go to CloudWatch, where the JSON ones can be queried with Logs Insights."""
    package = logging.getLogger("imgsearch")
    if not package.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(LogFormatter())
        package.addHandler(handler)
        package.setLevel(logging.INFO)
        package.propagate = False


class Claude:
    """The Anthropic client and the daily spend cap, made on first use and shared by query
    understanding and the search agent: the API key comes from SSM (or the environment),
    and the day's spending is counted in DynamoDB (or in memory)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._parts: tuple[Any, Budget] | None = None
        self._lock = threading.Lock()

    def parts(self) -> tuple[Any, Budget]:
        with self._lock:
            if self._parts is None:
                self._parts = self._make()
            return self._parts

    def _make(self) -> tuple[Any, Budget]:
        import anthropic  # only needed when a Claude feature is turned on

        settings = self.settings
        api_key = None
        if settings.anthropic_key_parameter:
            from imgsearch.aws import ssm_secret

            api_key = ssm_secret(settings.anthropic_key_parameter)
        limit = settings.understand_daily_limit_usd
        budget: Budget = (
            DynamoBudget(settings.understand_budget_table, limit)
            if settings.understand_budget_table
            else MemoryBudget(limit)
        )
        # No retries: a failed call falls back to a plain search, which beats waiting.
        return anthropic.Anthropic(api_key=api_key, max_retries=0), budget


def _lazy[T](
    make: Callable[[], T], error: Callable[[str], Exception], what: str
) -> Callable[[], T]:
    """`make()` on first use, kept once it succeeds; a failure is retried next time."""
    made: list[T] = []
    lock = threading.Lock()

    def get() -> T:
        with lock:
            if not made:
                try:
                    made.append(make())
                except Exception as exc:
                    log.warning("%s unavailable: %s", what, type(exc).__name__)
                    raise error(f"{what} is unavailable right now") from exc
            return made[0]

    return get


STATIC_DIR = Path(__file__).parent / "static"
# Windows can map .js to text/plain through the registry, and browsers refuse to run a
# module script served that way; the web app's files must not depend on the host.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")


class ImmutableStaticFiles(StaticFiles):
    """Static files whose names change with their contents, so browsers keep them a year."""

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["cache-control"] = "public, max-age=31536000, immutable"
        return response


# Security headers --------------------------------------------------------------------

# Sent with every response of the search app.
BASE_HEADERS = {
    "x-content-type-options": "nosniff",
    "referrer-policy": "strict-origin-when-cross-origin",
    "x-frame-options": "DENY",
    "cross-origin-opener-policy": "same-origin",
    "permissions-policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
}
# JSON and files: nothing in them may run or be framed.
API_CSP = "default-src 'none'; frame-ancestors 'none'"
# Interactive API docs (FastAPI's /docs and /redoc load their scripts from a CDN).
DOCS_PATHS = ("/docs", "/redoc")


def page_csp(thumbnail_base_url: str) -> str:
    """The web app's Content-Security-Policy: its own scripts and styles only (no inline
    code), thumbnails from their own host, the chosen photo shown from a blob: URL, and no
    framing. The pre-build fallback page has inline code, so its route relaxes this."""
    thumbs = urlsplit(thumbnail_base_url)
    thumb_origin = f" {thumbs.scheme}://{thumbs.netloc}" if thumbs.scheme and thumbs.netloc else ""
    return "; ".join(
        [
            "default-src 'self'",
            "script-src 'self'",
            "style-src 'self'",
            f"img-src 'self' blob: data:{thumb_origin}",
            "connect-src 'self'",
            "font-src 'self'",
            "object-src 'none'",
            "base-uri 'none'",
            "form-action 'self'",
            "frame-ancestors 'none'",
        ]
    )


def security_headers(path: str, content_type: str, https: bool, csp: str) -> dict[str, str]:
    headers = dict(BASE_HEADERS)
    if https:
        headers["strict-transport-security"] = "max-age=31536000"
    if path.startswith(DOCS_PATHS):
        return headers
    if content_type.startswith("text/html"):
        headers["content-security-policy"] = csp
    else:
        headers["content-security-policy"] = API_CSP
    return headers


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
Category = Annotated[str, Query(min_length=1, max_length=40, pattern=r"^[a-z]+$")]
CategoryForm = Annotated[str | None, Form(min_length=1, max_length=40, pattern=r"^[a-z]+$")]
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

# Stage timings of the request being served, for its log record (see `request_id`). The
# middleware puts a fresh dict here; endpoints add to it through `_note`. A sync endpoint
# runs in a thread with a copy of the context, which holds the same dict.
_STAGES: contextvars.ContextVar[dict[str, float] | None] = contextvars.ContextVar(
    "stages", default=None
)


def _note(timings: dict[str, float]) -> None:
    """Add stage timings (ms) to the current request's log record."""
    stages = _STAGES.get()
    if stages is not None:
        stages.update(timings)


def _ms_since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody


class ImageInfo(BaseModel):
    id: int
    filename: str
    width: int
    height: int
    thumbnail_url: str
    caption: str | None
    colours: dict[str, float]
    author: str | None
    licence: str | None
    source_url: str | None
    categories: list[str]
    # Open Images labels a person marked present (empty without a label index).
    labels: list[str]


class Hit(ImageInfo):
    score: float


class UnderstandingInfo(BaseModel):
    """What a text search actually searched for, when query understanding was asked for."""

    search_text: str
    exclude: list[str]
    source: str  # llm | fallback (the model call failed) | skipped (the router said no)
    route: str | None
    model: str | None
    error: str | None
    latency_ms: float
    cost_usd: float


class SearchResponse(BaseModel):
    results: list[Hit]
    timings_ms: dict[str, float]
    understanding: UnderstandingInfo | None = None


class AgentMessage(BaseModel):
    role: Literal["user", "assistant"]
    # Bounded here so an oversized body is refused while parsing; check_conversation then
    # applies the exact rules (e.g. the person's messages are shorter than replies).
    content: str = Field(max_length=MAX_REPLY_CHARS)
    # For the agent's replies: the photo ids shown, in order.
    results: list[int] = Field(default=[], max_length=RESULTS)


class AgentRequest(BaseModel):
    messages: list[AgentMessage] = Field(max_length=2 * MAX_TURNS)


class AgentInfo(BaseModel):
    source: str  # agent, or fallback (a plain search of the last message)
    model: str
    error: str | None
    model_calls: int
    tool_calls: list[dict[str, Any]]
    latency_ms: float
    cost_usd: float


class AgentResponse(BaseModel):
    reply: str
    results: list[Hit]
    agent: AgentInfo


class ClaimInfo(BaseModel):
    text: str
    image_ids: list[int]


class AskInfo(BaseModel):
    source: str  # llm, or fallback (the photos without an answer)
    model: str
    error: str | None
    search_text: str
    exclude: list[str]
    latency_ms: dict[str, float]
    cost_usd: float


class AskResponse(BaseModel):
    answer: str
    answerable: bool
    claims: list[ClaimInfo]
    results: list[Hit]  # the photos the answer was read from
    info: AskInfo


class GalleryResponse(BaseModel):
    results: list[ImageInfo]
    next_cursor: int | None
    total: int | None


class CaptionResponse(BaseModel):
    caption: str
    timings_ms: dict[str, float]


class CategoryInfo(BaseModel):
    name: str
    prompt: str
    threshold: float
    images: int


class CategoriesResponse(BaseModel):
    categories: list[CategoryInfo]


class Health(BaseModel):
    status: Literal["ok"]


class Ready(BaseModel):
    status: Literal["ready"]
    images: int
    image_encoder: str
    text_encoder: str
    index_versions: dict[str, str]
    shards: list[dict[str, Any]] | None = None


def wake_shards(transports: Sequence[Transport]) -> None:
    """Start cold shards loading now, in the background, so that they load alongside this
    service's model instead of after it (a cold start would otherwise pay for both)."""

    def ping(transport: Transport) -> None:
        try:
            transport({"op": "info"})
        except Exception:
            log.warning("a shard did not answer its wake-up call", exc_info=True)

    for transport in transports:
        threading.Thread(target=ping, args=(transport,), daemon=True).start()


def default_service_factory(settings: Settings) -> SearchService:
    started = time.perf_counter()
    transports = make_transports(settings.shards, settings.shard_timeout_seconds)
    wake_shards(transports)
    woken = time.perf_counter()
    image_encoder, text_encoder = make_encoders(settings)
    loaded = time.perf_counter()
    # The ONNX encoder loads the text graph at once and the image graph here, in the
    # background: a text search need not wait for it, and an image search waits only for
    # what is left of it.
    for encoder in {id(e): e for e in (image_encoder, text_encoder)}.values():
        load_rest = getattr(encoder, "load_rest_in_background", None)
        if load_rest is not None:
            load_rest()
    service = SearchService(
        CorpusPaths(settings.data_dir),
        image_encoder,
        text_encoder,
        live=settings.index_poll_seconds > 0,
        shards=transports or None,
    )
    done = time.perf_counter()
    log.info(
        json.dumps(
            {
                "event": "startup",
                "shards": len(transports),
                "wake_ms": round((woken - started) * 1000, 1),
                "encoders_ms": round((loaded - woken) * 1000, 1),
                "service_ms": round((done - loaded) * 1000, 1),
            }
        )
    )
    return service


def _check_shards(service: SearchService) -> None:
    """Check the shards hold what the manifest says (they were woken before the model
    loaded, so by now they are usually ready)."""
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


ORIGIN_HEADER = "x-origin-auth"
# The Lambda Web Adapter's readiness check calls /healthz from inside the function.
ORIGIN_OPEN_PATHS = frozenset({"/healthz"})


class OriginGate:
    """Lets through only requests carrying the edge's shared secret (Settings.origin_secret).

    The secret is read from SSM on the first request, not at start-up, so a cold start does
    not wait for it. If it cannot be read, requests are refused (closed, not open)."""

    def __init__(
        self, secret: str, parameter: str, load: Callable[[str], str] | None = None
    ) -> None:
        self._secret = secret.encode()
        self._parameter = parameter
        self._load = load
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self._secret or self._parameter)

    def _value(self) -> bytes:
        if not self._secret:
            with self._lock:
                if not self._secret:
                    load = self._load
                    if load is None:
                        from imgsearch.aws import ssm_secret

                        load = ssm_secret
                    self._secret = load(self._parameter).encode()
        return self._secret

    def allows(self, path: str, sent: str | None) -> bool:
        if not self.enabled or path in ORIGIN_OPEN_PATHS:
            return True
        try:
            expected = self._value()
        except Exception:
            log.exception("could not read the origin secret; refusing requests")
            return False
        return bool(expected) and sent is not None and hmac.compare_digest(sent.encode(), expected)


def _info(
    record: ImageRecord, categories: list[str], labels: list[str], thumbs: str
) -> dict[str, Any]:
    return {
        "id": record.id,
        "filename": record.filename,
        "width": record.width,
        "height": record.height,
        "thumbnail_url": f"{thumbs}/{record.id}.webp",
        "caption": record.caption,
        "colours": record.colours,
        "author": record.author,
        "licence": record.licence,
        "source_url": record.source_url,
        "categories": categories,
        "labels": labels,
    }


def _to_response(
    result: SearchResult, service: SearchService, thumbs: str = "/thumbs"
) -> SearchResponse:
    ids = [h.id for h in result.hits]
    categories = service.categories_of(ids)
    labels = service.labels_of(ids)
    _note(result.timings_ms)
    return SearchResponse(
        results=[
            Hit(
                score=round(h.score, 6),
                **_info(h.record, categories[h.id], labels.get(h.id, []), thumbs),
            )
            for h in result.hits
        ],
        timings_ms=result.timings_ms,
    )


def _to_gallery(page: GalleryPage, service: SearchService, thumbs: str) -> GalleryResponse:
    ids = [r.id for r in page.records]
    categories = service.categories_of(ids)
    labels = service.labels_of(ids)
    return GalleryResponse(
        results=[
            ImageInfo(**_info(r, categories[r.id], labels.get(r.id, []), thumbs))
            for r in page.records
        ],
        next_cursor=page.next_cursor,
        total=page.total,
    )


def create_app(
    settings: Settings | None = None,
    service_factory: ServiceFactory = default_service_factory,
    understander: QueryUnderstander | None = None,
    understander_factory: Callable[[Settings], QueryUnderstander] | None = None,
    agent_factory: Callable[[Settings, SearchService], SearchAgent] | None = None,
    qa_factory: Callable[[Settings, SearchService], CollectionQA] | None = None,
    origin_gate: OriginGate | None = None,
) -> FastAPI:
    settings = settings or Settings()
    _log_to_stderr()
    if settings.role == "shard":
        return create_shard_app(settings)
    if settings.role == "caption":
        return create_caption_app(settings)
    limits = ImageLimits(max_bytes=settings.max_upload_bytes, max_pixels=settings.max_image_pixels)
    paths = CorpusPaths(settings.data_dir)
    thumbs = settings.thumbnail_base_url.rstrip("/")
    csp = page_csp(settings.thumbnail_base_url)
    # An upload plus its form fields and multipart framing.
    max_body = settings.max_upload_bytes + 64 * 1024
    gate = origin_gate or OriginGate(settings.origin_secret, settings.origin_secret_parameter)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        app.state.service = service_factory(settings)
        log.info("loaded %d images", len(app.state.service))
        if app.state.service.sharded:
            threading.Thread(target=_check_shards, args=(app.state.service,), daemon=True).start()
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
        declared = request.headers.get("content-length", "")
        stages: dict[str, float] = {}
        started = time.perf_counter()
        if not gate.allows(request.url.path, request.headers.get(ORIGIN_HEADER)):
            response = _error(403, "forbidden", "requests must come through the site")
        elif declared.isdigit() and int(declared) > max_body:
            # Refused before the body is read: the upload limit in the endpoints only
            # applies once a request's body has been received.
            response = _error(413, "too_large", f"requests are limited to {max_body} bytes")
        else:
            token = _STAGES.set(stages)
            try:
                response = await call_next(request)
            finally:
                _STAGES.reset(token)
        response.headers["x-request-id"] = rid
        https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
        content_type = response.headers.get("content-type", "")
        for name, value in security_headers(request.url.path, content_type, https, csp).items():
            response.headers.setdefault(name, value)
        if request.url.path.startswith("/api/"):
            # One JSON line per API request: the path and timings, never the query or
            # the upload, so the logs hold no search text.
            log.info(
                json.dumps(
                    {
                        "event": "request",
                        "id": rid,
                        "method": request.method,
                        "path": request.url.path,
                        "status": response.status_code,
                        "ms": _ms_since(started),
                        "stages": stages,
                    }
                )
            )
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

    @app.exception_handler(UnderstandingUnavailableError)
    async def understanding_error(_: Request, exc: UnderstandingUnavailableError) -> JSONResponse:
        if isinstance(exc, UnderstandingSetupError):
            return _error(503, "understanding_unavailable", str(exc))
        return _error(400, "no_understanding", str(exc))

    @app.exception_handler(AgentUnavailableError)
    async def agent_error(_: Request, exc: AgentUnavailableError) -> JSONResponse:
        if isinstance(exc, AgentSetupError):
            return _error(503, "agent_unavailable", str(exc))
        return _error(400, "no_agent", str(exc))

    @app.exception_handler(AskUnavailableError)
    async def ask_error(_: Request, exc: AskUnavailableError) -> JSONResponse:
        if isinstance(exc, AskSetupError):
            return _error(503, "ask_unavailable", str(exc))
        return _error(400, "no_ask", str(exc))

    @app.exception_handler(ConversationError)
    async def conversation_error(_: Request, exc: ConversationError) -> JSONResponse:
        return _error(400, "bad_conversation", str(exc))

    @app.exception_handler(LabelsUnavailableError)
    async def labels_error(_: Request, exc: LabelsUnavailableError) -> JSONResponse:
        return _error(400, "no_labels", str(exc))

    @app.exception_handler(UnknownCategoryError)
    async def category_error(_: Request, exc: UnknownCategoryError) -> JSONResponse:
        return _error(400, "unknown_category", str(exc))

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
        category: Category | None = None,
        hybrid: bool = False,
        understand: bool = False,
    ) -> SearchResponse:
        svc = service(request)
        if not understand:
            result = svc.search_by_text(
                q.strip(), k=k, colour=colour, category=category, hybrid=hybrid
            )
            return _to_response(result, svc, thumbs)
        u = understanding().understand(q)
        result = svc.search_by_text(
            u.plan.search_text,
            k=k,
            colour=colour,
            category=category,
            hybrid=hybrid,
            exclude=u.plan.exclude,
        )
        response = _to_response(result, svc, thumbs)
        response.timings_ms = {"understand": round(u.latency_ms, 3), **response.timings_ms}
        _note({"understand": round(u.latency_ms, 3)})
        summary = u.summary()
        summary.pop("usage")
        response.understanding = UnderstandingInfo(**summary)
        return response

    claude = Claude(settings)

    def default_understander(s: Settings) -> QueryUnderstander:
        client, budget = claude.parts()
        return QueryUnderstander(
            client,
            model=s.understand_model,
            timeout_seconds=s.understand_timeout_seconds,
            budget=budget,
        )

    def default_agent(s: Settings, svc: SearchService) -> SearchAgent:
        client, budget = claude.parts()
        return SearchAgent(
            client, svc, model=s.agent_model, timeout_seconds=s.agent_timeout_seconds, budget=budget
        )

    lazy_understander = _lazy(
        lambda: (understander_factory or default_understander)(settings),
        UnderstandingSetupError,
        "query understanding",
    )

    def understanding() -> QueryUnderstander:
        """The query understander, made on first use."""
        if understander is not None:
            return understander
        if not settings.understand_model:
            raise UnderstandingUnavailableError("query understanding is not enabled here")
        return lazy_understander()

    agents: dict[int, Callable[[], SearchAgent]] = {}

    def agent_for(svc: SearchService) -> SearchAgent:
        """The search agent for this service (one per loaded service), made on first use."""
        if not settings.agent_model:
            raise AgentUnavailableError("the search agent is not enabled here")
        key = id(svc)
        if key not in agents:
            agents[key] = _lazy(
                lambda: (agent_factory or default_agent)(settings, svc),
                AgentSetupError,
                "the search agent",
            )
        return agents[key]()

    def default_qa(s: Settings, svc: SearchService) -> CollectionQA:
        client, budget = claude.parts()
        base = s.thumbnail_base_url
        photos = (
            url_photos(base)
            if base.startswith(("http://", "https://"))
            else local_photos(paths.thumbs)
        )
        return CollectionQA(
            client,
            svc,
            photos,
            model=s.ask_model,
            timeout_seconds=s.ask_timeout_seconds,
            budget=budget,
        )

    askers: dict[int, Callable[[], CollectionQA]] = {}

    def qa_for(svc: SearchService) -> CollectionQA:
        if not settings.ask_model:
            raise AskUnavailableError("questions about the collection are not enabled here")
        key = id(svc)
        if key not in askers:
            askers[key] = _lazy(
                lambda: (qa_factory or default_qa)(settings, svc), AskSetupError, "questions"
            )
        return askers[key]()

    @app.get("/api/v1/ask")
    def ask(
        request: Request, q: Annotated[str, Query(min_length=1, max_length=300)]
    ) -> AskResponse:
        """A question about the collection, answered from the photos a search for it finds,
        with each claim citing the photos that show it."""
        svc = service(request)
        answer = qa_for(svc).ask(q)
        _note({f"ask_{k}": round(v, 3) for k, v in answer.latency_ms.items()})
        response = _to_response(SearchResult(hits=answer.hits), svc, thumbs)
        return AskResponse(
            answer=answer.answer,
            answerable=answer.answerable,
            claims=[ClaimInfo(text=c.text, image_ids=c.image_ids) for c in answer.claims],
            results=response.results,
            info=AskInfo(
                source=answer.source,
                model=answer.model,
                error=answer.error,
                search_text=answer.search_text,
                exclude=answer.exclude,
                latency_ms={k: round(v, 1) for k, v in answer.latency_ms.items()},
                cost_usd=round(answer.cost_usd, 6),
            ),
        )

    @app.post("/api/v1/agent")
    def agent(request: Request, body: AgentRequest) -> AgentResponse:
        """One turn of a conversational search: the conversation so far (with the photo ids
        shown after each reply) in, a short reply and the photos to show out."""
        svc = service(request)
        turns = [Turn(role=m.role, content=m.content, results=m.results) for m in body.messages]
        answer = agent_for(svc).reply(turns)
        _note({"agent": round(answer.latency_ms, 3)})
        response = _to_response(SearchResult(hits=answer.hits), svc, thumbs)
        return AgentResponse(
            reply=answer.text,
            results=response.results,
            agent=AgentInfo(
                source=answer.source,
                model=answer.model,
                error=answer.error,
                model_calls=answer.model_calls,
                tool_calls=[
                    {"name": c.name, "input": c.input, "error": c.error} for c in answer.tool_calls
                ],
                latency_ms=round(answer.latency_ms, 1),
                cost_usd=round(answer.cost_usd, 6),
            ),
        )

    @app.post("/api/v1/search/image")
    async def search_image(
        request: Request,
        image: Annotated[UploadFile, File()],
        k: Annotated[int, Form(ge=1, le=MAX_K)] = 12,
        colour: Annotated[Colour | None, Form()] = None,
        category: CategoryForm = None,
    ) -> SearchResponse:
        # Read at most one byte past the limit, so an oversized upload is never held whole.
        data = await image.read(settings.max_upload_bytes + 1)
        started = time.perf_counter()
        decoded = await asyncio.to_thread(load_image, data, limits)
        _note({"decode": _ms_since(started)})
        svc = service(request)
        # The model runs in a worker thread: on the event loop it would hold up every other
        # request for the length of an image encode (measured: uploads stuck at ~3/s).
        return await asyncio.to_thread(
            lambda: _to_response(
                svc.search_by_image(decoded, k=k, colour=colour, category=category), svc, thumbs
            )
        )

    @app.post("/api/v1/search/combined")
    async def search_combined(
        request: Request,
        image: Annotated[UploadFile, File()],
        q: Annotated[str, Form(min_length=1, max_length=300)],
        text_weight: Annotated[float, Form(ge=0, le=1)] = DEFAULT_TEXT_WEIGHT,
        k: Annotated[int, Form(ge=1, le=MAX_K)] = 12,
        colour: Annotated[Colour | None, Form()] = None,
        category: CategoryForm = None,
    ) -> SearchResponse:
        data = await image.read(settings.max_upload_bytes + 1)
        started = time.perf_counter()
        decoded = await asyncio.to_thread(load_image, data, limits)
        _note({"decode": _ms_since(started)})
        svc = service(request)
        return await asyncio.to_thread(
            lambda: _to_response(
                svc.search_combined(
                    decoded,
                    q.strip(),
                    k=k,
                    colour=colour,
                    text_weight=text_weight,
                    category=category,
                ),
                svc,
                thumbs,
            )
        )

    captions: dict[str, Any] = {}  # the caption client, made on first use
    captions_lock = threading.Lock()

    def caption_call(request: dict[str, Any]) -> dict[str, Any]:
        with captions_lock:
            if "call" not in captions:
                captions["call"] = caption_client(
                    settings.caption,
                    settings.models_dir / "blip-base",
                    settings.caption_timeout_seconds,
                )
        return captions["call"](request)  # type: ignore[no-any-return]

    @app.post("/api/v1/caption")
    async def caption(
        image: Annotated[UploadFile, File()],
        beams: Annotated[int, Form(ge=1, le=MAX_BEAMS)] = MAX_BEAMS,
    ) -> CaptionResponse:
        """Describe an uploaded photo in a sentence (BLIP, beam search as in the MSc)."""
        if not settings.caption:
            raise HTTPException(status_code=503, detail="captions are not enabled here")
        data = await image.read(settings.max_upload_bytes + 1)
        decoded = load_image(data, limits)
        timer = time.perf_counter()
        packed = pack_image(decoded)
        try:
            reply = await asyncio.to_thread(
                caption_call, {"op": "caption", "image": packed, "beams": beams}
            )
        except Exception as exc:
            log.error("caption service failed: %s", exc)
            raise HTTPException(status_code=503, detail="captioning is unavailable") from exc
        if "error" in reply:
            log.error("caption service error: %s", reply["error"])
            raise HTTPException(status_code=503, detail="captioning is unavailable")
        timings = {**reply.get("timings_ms", {})}
        timings["total"] = round((time.perf_counter() - timer) * 1000, 1)
        _note({f"caption_{k}": v for k, v in timings.items()})
        return CaptionResponse(caption=str(reply["caption"]), timings_ms=timings)

    @app.get("/api/v1/search/colour")
    def search_colour(request: Request, colour: Colour, k: K = 12) -> SearchResponse:
        svc = service(request)
        return _to_response(svc.browse_colour(colour, k=k), svc, thumbs)

    @app.get("/api/v1/search/category")
    def search_category(request: Request, category: Category, k: K = 12) -> SearchResponse:
        svc = service(request)
        return _to_response(svc.browse_category(category, k=k), svc, thumbs)

    @app.get("/api/v1/categories")
    def categories(request: Request) -> CategoriesResponse:
        index = service(request).categories
        if index is None:
            return CategoriesResponse(categories=[])
        counts = index.counts()
        return CategoriesResponse(
            categories=[
                CategoryInfo(
                    name=n,
                    prompt=CATEGORY_PROMPTS.get(n, ""),
                    threshold=round(float(t), 4),
                    images=counts[n],
                )
                for n, t in zip(index.names, index.thresholds, strict=True)
            ]
        )

    @app.get("/api/v1/gallery")
    def gallery(
        request: Request,
        after: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 24,
        colour: Colour | None = None,
        category: Category | None = None,
        licence: Annotated[str | None, Query(min_length=1, max_length=200)] = None,
    ) -> GalleryResponse:
        """Every image in id order, a page at a time. Pass `next_cursor` back as `after`."""
        svc = service(request)
        page = svc.gallery(after, limit, colour=colour, category=category, licence=licence)
        return _to_gallery(page, svc, thumbs)

    @app.get("/api/v1/stats")
    def stats(request: Request) -> dict[str, Any]:
        """Collection statistics: counts by category, colour, licence and shape, and what
        the bulk build dropped."""
        return service(request).stats()

    @app.get("/api/v1/images/{image_id}")
    def get_image(request: Request, image_id: int) -> ImageInfo:
        svc = service(request)
        record = svc.store.get(image_id)
        if record is None:
            raise HTTPException(status_code=404, detail="image not found")
        return ImageInfo(
            **_info(
                record,
                svc.categories_of([image_id])[image_id],
                svc.labels_of([image_id]).get(image_id, []),
                thumbs,
            )
        )

    @app.get("/thumbs/{image_id}.webp", include_in_schema=False)
    def thumbnail(image_id: int) -> FileResponse:
        path = paths.thumb(image_id)  # an int id can't escape the thumbs directory
        if not path.is_file():
            raise HTTPException(status_code=404, detail="thumbnail not found")
        return FileResponse(
            path, media_type="image/webp", headers={"cache-control": "public, max-age=86400"}
        )

    web_index = settings.web_dir / "index.html"
    has_web = web_index.is_file()

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        # The page itself is never cached by browsers (it names the current asset files);
        # the Cloudflare Worker keeps its own copy and refreshes it on every view.
        if has_web:
            return FileResponse(web_index, headers={"cache-control": "no-cache"})
        # The fallback page keeps its script and styles inline, so its policy allows them.
        fallback_csp = csp.replace("script-src 'self'", "script-src 'self' 'unsafe-inline'")
        fallback_csp = fallback_csp.replace("style-src 'self'", "style-src 'self' 'unsafe-inline'")
        return FileResponse(
            STATIC_DIR / "index.html",
            headers={"cache-control": "no-cache", "content-security-policy": fallback_csp},
        )

    if has_web and (settings.web_dir / "assets").is_dir():
        # Vite names each asset by a hash of its contents, so a name never changes meaning.
        app.mount(
            "/assets",
            ImmutableStaticFiles(directory=settings.web_dir / "assets"),
            name="assets",
        )
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def create_shard_app(settings: Settings) -> FastAPI:
    """One part of a split index, for a router (see imgsearch.shards). Not public: on
    Lambda it has no function URL and only the router may invoke it."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        app.state.shard = ShardService(settings.data_dir, SHARD_MAX_K)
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


def create_caption_app(settings: Settings) -> FastAPI:
    """BLIP captions for the API, in a function of its own so that the search function's
    image and start-up stay small. Not public, like a shard."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        app.state.captions = CaptionService(settings.models_dir / "blip-base")
        log.info("caption service ready")
        yield

    app = FastAPI(
        title="Multimodal Image Search captions",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.get("/healthz")
    def healthz() -> Health:
        return Health(status="ok")

    def handle(request: Request, body: Annotated[dict[str, Any], Body()]) -> dict[str, Any]:
        return request.app.state.captions.handle(body)  # type: ignore[no-any-return]

    app.post("/internal/v1/caption")(handle)
    app.post("/events")(handle)
    return app
