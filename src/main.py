import os

from api import create_agent_app
from qa_agent import QAAgent

title = "Document Expert Agent"
mongo_url: str = os.getenv("MONGO_URL", "mongodb://localhost:27017")
db_name: str = os.getenv("DB_NAME", "document-expert-db")
agent = QAAgent(mongo_url=mongo_url, db_name=db_name)
app = create_agent_app(agent, title=title, mongo_url=mongo_url, db_name=db_name)
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logging.getLogger("pymongo").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)
