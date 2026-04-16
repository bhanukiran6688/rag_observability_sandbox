from fastapi import FastAPI

from app.api.routes import router as api_router
from app.config import get_settings
from app.observability.logger import configure_logging
from app.observability.tracer import configure_tracing

settings = get_settings()

configure_logging(settings.LOG_LEVEL)
if settings.ENABLE_TRACING:
    configure_tracing(settings)


app = FastAPI(title=settings.APP_NAME, debug=settings.APP_DEBUG)

app.include_router(api_router, prefix="/api")
