import os
from dotenv import load_dotenv

load_dotenv()

HF_TOKEN = os.environ["HF_TOKEN"]
HF_BASE_URL = os.environ["HF_BASE_URL"]
HF_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

# Casino location — override via .env if needed
CASINO_LAT = float(os.environ.get("CASINO_LAT", "36.1147"))
CASINO_LON = float(os.environ.get("CASINO_LON", "-115.1728"))