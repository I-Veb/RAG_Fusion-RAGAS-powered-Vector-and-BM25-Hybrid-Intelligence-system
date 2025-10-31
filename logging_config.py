import logging
import sys
from pathlib import Path
from datetime import datetime
import json

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "module": record.module,
            "message": record.getMessage(),
        }
        return json.dumps(log_data)

def setup_logging():
    formatter = JSONFormatter()
    
    handlers = [
        logging.FileHandler(LOG_DIR / "rag_system.log"),
        logging.StreamHandler(sys.stdout)
    ]
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=handlers
    )
    
    for handler in handlers:
        handler.setFormatter(formatter)