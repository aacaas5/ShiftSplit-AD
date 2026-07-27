import subprocess
from datetime import datetime, timezone
from utils.io import save_json


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def save_experiment_metadata(path, **details):
    data = {"timestamp": datetime.now(timezone.utc).isoformat(), "git_commit": git_commit(), **details}
    save_json(data, path)
    return data
