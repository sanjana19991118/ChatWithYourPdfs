from pathlib import Path
from dotenv import load_dotenv
from fastapi.responses import FileResponse

load_dotenv()  # Loads GEMINI_API_KEY from .env

# Add this route to app.py to serve your HTML directly at http://127.0.0.1:8000
FRONTEND_FILE = Path(__file__).resolve().parent.parent / "frontend" / "index.html"

@app.get("/")
async def serve_ui():
    return FileResponse(FRONTEND_FILE)