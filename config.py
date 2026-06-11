import os
from dotenv import load_dotenv

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN", None)
DEFAULT_PROFILE = os.getenv("DEFAULT_PROFILE", "quality")
DEFAULT_OUTPUT_DIR = os.getenv("DEFAULT_OUTPUT_DIR", "outputs")
DEFAULT_SEED = int(os.getenv("DEFAULT_SEED", 42))
