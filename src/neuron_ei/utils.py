import os
from pathlib import Path


# -------
# Path helper
# -------

def repository_root(release_dir: Path) -> Path:
    for start in (release_dir, Path.cwd(), Path(__file__).parent):
        for candidate in (start, *start.parents):
            if (candidate / ".git").exists():
                return candidate.resolve()
    raise ValueError("Cannot detect the working repository; pass repository_root explicitly")

def relative_path(path: str | Path, repository_root: Path) -> str:
    path = Path(path)
    if path.is_absolute():
        path = Path(os.path.relpath(path, repository_root))
    return path.as_posix()
