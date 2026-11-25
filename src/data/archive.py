"""Read the pinned Kaggle ZIP without keeping an archive copy on disk."""

import io
import os
import re
from dataclasses import dataclass, field

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry


DATASET = "kmader/rsna-bone-age"
VERSION = 2
DATASET_VERSION = f"{DATASET}/versions/{VERSION}"
ARCHIVE_URL = (
    f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}"
    f"?datasetVersionNumber={VERSION}"
)
CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")


class KaggleRangeError(OSError):
    """An archive byte range could not be retrieved reliably."""


@dataclass(frozen=True)
class ArchiveLocation:
    url: str = field(repr=False)
    size: int


def archive_session() -> requests.Session:
    """Create an HTTP session with bounded retries for transient GET failures."""
    session = requests.Session()
    retries = Retry(
        total=2, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504)
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))
    return session


def resolve_archive(session: requests.Session) -> ArchiveLocation:
    """Resolve the official versioned URL and require a byte-range response."""
    with get_range(session, ARCHIVE_URL, 0, 0) as response:
        total = int(CONTENT_RANGE.fullmatch(response.headers["Content-Range"])[3])
        return ArchiveLocation(response.url, total)


def get_range(session: requests.Session, url: str, start: int, stop: int):
    """Request an inclusive range and validate its bounds before reading the body."""
    try:
        response = session.get(
            url, headers={"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"},
            stream=True, timeout=(20, 90),
        )
    except requests.RequestException:
        raise KaggleRangeError(f"Kaggle range {start}-{stop} could not be opened") from None
    bounds = CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
    if response.status_code != 206 or not bounds or (int(bounds[1]), int(bounds[2])) != (start, stop):
        status = response.status_code
        response.close()
        raise KaggleRangeError(f"Kaggle did not return the requested range {start}-{stop} (HTTP {status})")
    return response


class RemoteArchive(io.RawIOBase):
    """Seekable read-only ZIP input with one bounded HTTP block in memory."""

    def __init__(self, session: requests.Session, location: ArchiveLocation, block_size=16 * 1024**2):
        super().__init__()
        self.session = session
        self.location = location
        self.block_size = block_size
        self.position = 0
        self.block_start = 0
        self.block = b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        origins = {
            os.SEEK_SET: 0,
            os.SEEK_CUR: self.position,
            os.SEEK_END: self.location.size,
        }
        if whence not in origins or origins[whence] + offset < 0:
            raise ValueError("Invalid seek in the Kaggle ZIP")
        self.position = origins[whence] + offset
        return self.position

    def read(self, size=-1):
        remaining = max(0, self.location.size - self.position)
        size = remaining if size is None or size < 0 else min(size, remaining)
        parts = []
        while size:
            if not self.block_start <= self.position < self.block_start + len(self.block):
                self._load_block()
            offset = self.position - self.block_start
            part = self.block[offset : offset + size]
            parts.append(part)
            self.position += len(part)
            size -= len(part)
        return b"".join(parts)

    def _load_block(self):
        start = self.position // self.block_size * self.block_size
        stop = min(start + self.block_size, self.location.size) - 1
        with get_range(self.session, self.location.url, start, stop) as response:
            bounds = CONTENT_RANGE.fullmatch(response.headers["Content-Range"])
            if int(bounds[3]) != self.location.size:
                raise KaggleRangeError("Kaggle archive size changed during the audit")
            try:
                block = response.content
            except requests.RequestException:
                raise KaggleRangeError(f"Kaggle range {start}-{stop} could not be read") from None
        if len(block) != stop - start + 1:
            raise KaggleRangeError(f"Truncated Kaggle range {start}-{stop}")
        self.block_start, self.block = start, block
