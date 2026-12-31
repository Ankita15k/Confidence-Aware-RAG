from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"

MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10 MB

ALLOWED_EXTENSIONS = {".pdf", ".txt"}


def ensure_upload_directory() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
# Answer generation configuration
GENERATION_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
GENERATION_MAX_NEW_TOKENS = 256
GENERATION_TEMPERATURE = 0.2
GENERATION_DEVICE = "cpu"
