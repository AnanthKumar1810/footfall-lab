"""Container entry point. Publish the port to host loopback only."""

from pathlib import Path

from footfall.api import create_app

app = create_app(Path("/app"))
