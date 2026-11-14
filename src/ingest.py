from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

DATASET_URL = "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K"


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def require_checksum(path: Path, expected: str) -> str:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Expected {expected}, got {actual}.")
    return actual


def fetch_parquet(directory: Path, name: str, revision: str, expected: str) -> Path:
    target = directory / f"{name}.parquet"
    if target.is_file():
        require_checksum(target, expected)
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"{DATASET_URL}/resolve/{revision}/data/{target.name}"
    temporary = None
    try:
        with NamedTemporaryFile(dir=target.parent, delete=False) as sink:
            temporary = Path(sink.name)
            with urlopen(url, timeout=45) as response:
                copyfileobj(response, sink, length=1024 * 1024)
        require_checksum(temporary, expected)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target
