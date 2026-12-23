from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from backend.api.auth_routes import router as auth_router
from backend.api.routes import router as api_router
from backend.core.config import settings
from backend.core.metrics import metrics_store
from backend.database.session import Base, engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version="0.1.0",
    description="Multimodal Skin Disease Classification & Fairness Intelligence Platform (Academic Research Only)",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.middleware("http")
async def security_headers_and_metrics_middleware(request: Request, call_next):
    metrics_store.inc_request()
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    return response

app.include_router(api_router)
app.include_router(auth_router)


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": settings.APP_NAME, "environment": settings.APP_ENV}


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics():
    return metrics_store.render_prometheus()
