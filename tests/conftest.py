import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["DOCUCLAIM_DB_PATH"] = str(Path(tempfile.mkdtemp()) / "test.sqlite3")
