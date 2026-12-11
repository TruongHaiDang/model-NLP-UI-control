import errno
import os
import shutil
import tempfile
from pathlib import Path


def atomic_write(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def atomic_link(source: Path, destination: Path) -> None:
    """Publish another name for an immutable checkpoint in the same run directory."""
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        link = Path(directory) / destination.name
        try:
            os.link(source, link)
        except OSError as error:
            if error.errno not in {errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV}:
                raise
            shutil.copyfile(source, link)
        os.replace(link, destination)
