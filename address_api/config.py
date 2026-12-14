"""
Settings. Every value can be changed with an environment variable, e.g. (PowerShell):

    $env:ADDRESS_API_PORT = "8002"
    $env:ADDRESS_API_DEFAULT_MODEL = "gemma4:e4b"
"""
import os


def _env(name, default):
    return os.environ.get(name, default)


class Settings:
    # Server. 127.0.0.1 = only this laptop can call the API (addresses are personal data).
    # Use 0.0.0.0 only if other machines must call it.
    host = _env("ADDRESS_API_HOST", "127.0.0.1")
    # 8000 = LGD parser, 8001 = "Sikkim Address Parser 2.0.0" (app.main) -> use 8002
    port = int(_env("ADDRESS_API_PORT", "8002"))

    # Ollama (local LLM server)
    ollama_base_url = _env("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")

    # Model used when the request does not name one
    default_model = _env("ADDRESS_API_DEFAULT_MODEL", "gemma3:1b")

    # Models a request may ask for (comma separated)
    allowed_models = [m.strip() for m in
                      _env("ADDRESS_API_ALLOWED_MODELS", "gemma3:1b,gemma3:4b,gemma4:e4b").split(",")
                      if m.strip()]

    # Request limits
    max_address_length = int(_env("ADDRESS_API_MAX_ADDRESS_LENGTH", "500"))
    max_batch_size = int(_env("ADDRESS_API_MAX_BATCH_SIZE", "50"))

    @property
    def ollama_chat_url(self):
        return f"{self.ollama_base_url}/api/chat"

    @property
    def ollama_tags_url(self):
        return f"{self.ollama_base_url}/api/tags"


settings = Settings()
