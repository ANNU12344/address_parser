"""
FastAPI app: routes only. Logic is in service.py, data shapes in schemas.py.

Endpoints
  GET  /health        is Ollama up, is the model installed
  POST /parse         one address   -> structured JSON
  POST /parse/batch   many addresses -> one result per address (a failure does not stop the rest)
  GET  /docs          interactive page to try the API
"""
import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from . import __version__, service
from .config import settings
from .schemas import (BatchItem, BatchParseRequest, BatchParseResponse, ErrorResponse,
                      HealthResponse, ParseRequest, ParseResponse)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(
    title="Sikkim Address Parser API",
    description="Parses a free-text Sikkim address into structured JSON using a local "
                "Ollama LLM (Gemma) plus strict validation: every value is text written "
                "in the input address.",
    version=__version__,
)

ERROR_RESPONSES = {code: {"model": ErrorResponse} for code in (400, 502, 503, 504)}


@app.exception_handler(service.ParserError)
async def parser_error_handler(request: Request, exc: service.ParserError):
    return JSONResponse(status_code=exc.status_code,
                        content={"error": exc.error, "detail": exc.detail})


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health():
    models = service.installed_models()
    reachable = models is not None
    model_ok = reachable and settings.default_model in models
    return HealthResponse(
        status="ok" if model_ok else "degraded",
        ollama_reachable=reachable,
        default_model=settings.default_model,
        default_model_installed=model_ok,
        installed_models=models or [],
    )


# Plain "def" (not async): FastAPI runs it in a worker thread, so a slow
# LLM call does not block other requests.
@app.post("/parse", response_model=ParseResponse, responses=ERROR_RESPONSES, tags=["parse"])
def parse_one(req: ParseRequest):
    model = service.resolve_model(req.model)
    result, ms = service.parse_address(req.address, model)
    return ParseResponse(
        input_address=result["input_address"],
        parsed_address=result["parsed_address"],
        flags=result.get("flags", []),
        tags=result.get("tags", []),
        lgd=result.get("lgd"),
        model=model,
        time_ms=ms,
    )


@app.post("/parse/batch", response_model=BatchParseResponse, responses=ERROR_RESPONSES, tags=["parse"])
def parse_batch(req: BatchParseRequest):
    model = service.resolve_model(req.model)
    results = []
    for address in req.addresses:
        try:
            result, ms = service.parse_address(address, model)
            results.append(BatchItem(input_address=address, success=True,
                                     parsed_address=result["parsed_address"],
                                     flags=result.get("flags", []), tags=result.get("tags", []),
                                     lgd=result.get("lgd"),
                                     time_ms=ms))
        except service.ParserError as e:
            if e.error == "ollama_unreachable":
                raise                       # no point trying the remaining addresses
            results.append(BatchItem(input_address=address, success=False,
                                     error=f"{e.error}: {e.detail}", time_ms=0))
    ok = sum(1 for r in results if r.success)
    return BatchParseResponse(model=model, total=len(results), succeeded=ok,
                              failed=len(results) - ok, results=results)
