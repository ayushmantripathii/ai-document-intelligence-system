from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from starlette.requests import Request
from starlette.exceptions import HTTPException as StarletteHTTPException

from routes.qa import router as qa_router
from routes.summarize import router as summarize_router
from routes.upload import router as upload_router

load_dotenv()

app = FastAPI(
    title="AI Document Intelligence System",
    description="Upload documents, summarize content, and ask contextual questions.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload_router, tags=["Upload"])
app.include_router(summarize_router, tags=["Summarize"])
app.include_router(qa_router, tags=["Q&A"])


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    print(f"[ERROR] HTTP exception on {request.url.path}: {exc.detail}")
    return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail)})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    print(f"[ERROR] Validation error on {request.url.path}: {exc}")
    return JSONResponse(status_code=422, content={"error": "Invalid request payload."})


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    print(f"[ERROR] Unhandled exception on {request.url.path}: {exc}")
    return JSONResponse(status_code=500, content={"error": "Internal server error."})


@app.get("/")
def health_check() -> dict:
    return {"message": "AI Document Intelligence System backend is running."}
