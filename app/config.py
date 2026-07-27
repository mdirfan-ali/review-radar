from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    gemini_api_key: str
    llm_model: str = "gemini-2.5-flash"
    class Config:
        env_file = ".env"

settings = Settings()