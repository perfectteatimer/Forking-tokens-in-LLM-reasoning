from pathlib import Path

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi_offline import FastAPIOffline

from .routes import router

static = Path(__file__).with_name("static")


def home():
    return FileResponse(static / "index.html")


def create_app():
    app = FastAPIOffline(title="Forking Tokens", version="1.0", redoc_url=None)
    app.include_router(router)
    app.mount("/static", StaticFiles(directory=static), name="static")
    app.add_api_route("/", home, include_in_schema=False)
    return app


app = create_app()
