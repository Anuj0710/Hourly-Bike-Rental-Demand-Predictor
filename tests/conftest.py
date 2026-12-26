import os
import tempfile

#Test must never write real database
os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/test.db"
os.environ.pop("API_KEY",None)