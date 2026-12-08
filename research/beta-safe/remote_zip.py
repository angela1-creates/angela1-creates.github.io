"""List or selectively extract files from the 20.9 GB remote ZIP via HTTP ranges."""

from __future__ import annotations

import argparse
import struct
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path


URL = "https://zenodo.org/api/records/15196867/files/dataset.zip/content"
ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "tmp" / "research-data" / "beta-safe"


@dataclass
class Entry:
    name: str
    method: int
    compressed_size: int
    uncompressed_size: int
    local_offset: int


def request_range(start: int | None = None, end: int | None = None, suffix: int | None = None) -> tuple[bytes, dict[str, str]]:
    request = urllib.request.Request(URL)
    if suffix is not None:
        request.add_header("Range", f"bytes=-{suffix}")
    elif start is not None:
        request.add_header("Range", f"bytes={start}-{'' if end is None else end}")
    with urllib.request.urlopen(request) as response:
        return response.read(), {key.lower(): value for key, value in response.headers.items()}


def zip64_values(extra: bytes) -> list[int]:
    position = 0
    while position + 4 <= len(extra):
        identifier, size = struct.unpack_from("<HH", extra, position)
        value = extra[position + 4 : position + 4 + size]
        if identifier == 0x0001:
            return [struct.unpack_from("<Q", value, offset)[0] for offset in range(0, len(value), 8)]
        position += 4 + size
    return []


def entries() -> list[Entry]:
    tail, headers = request_range(suffix=1_048_576)
    content_range = headers.get("content-range", "")
    total_size = int(content_range.rsplit("/", 1)[1]) if "/" in content_range else 20_889_661_515
    base = total_size - len(tail)
    locator = tail.rfind(b"PK\x06\x07")
    if locator < 0:
        raise RuntimeError("ZIP64 locator not found")
    _, _, zip64_offset, _ = struct.unpack_from("<4sLQL", tail, locator)
    zip64_position = zip64_offset - base
    _, _, _, _, _, _, _, count, central_size, central_offset = struct.unpack_from(
        "<4sQ2H2L4Q", tail, zip64_position
    )
    if central_offset < base:
        central, _ = request_range(central_offset, central_offset + central_size - 1)
        central_base = central_offset
    else:
        central = tail
        central_base = base
    position = central_offset - central_base
    output: list[Entry] = []
    for _ in range(count):
        header = struct.unpack_from("<4s6H3L5H2L", central, position)
        if header[0] != b"PK\x01\x02":
            raise RuntimeError("Invalid central-directory entry")
        name_length, extra_length, comment_length = header[10], header[11], header[12]
        name_start = position + 46
        name = central[name_start : name_start + name_length].decode("utf-8")
        extra = central[name_start + name_length : name_start + name_length + extra_length]
        uncompressed_size, compressed_size, local_offset = header[9], header[8], header[16]
        values = iter(zip64_values(extra))
        if uncompressed_size == 0xFFFFFFFF:
            uncompressed_size = next(values)
        if compressed_size == 0xFFFFFFFF:
            compressed_size = next(values)
        if local_offset == 0xFFFFFFFF:
            local_offset = next(values)
        output.append(Entry(name, header[4], compressed_size, uncompressed_size, local_offset))
        position += 46 + name_length + extra_length + comment_length
    return output


def extract(entry: Entry) -> Path:
    local_header, _ = request_range(entry.local_offset, entry.local_offset + 29)
    header = struct.unpack_from("<4s5H3L2H", local_header, 0)
    if header[0] != b"PK\x03\x04":
        raise RuntimeError(f"Invalid local header for {entry.name}")
    name_length, extra_length = header[9], header[10]
    data_start = entry.local_offset + 30 + name_length + extra_length
    compressed, _ = request_range(data_start, data_start + entry.compressed_size - 1)
    if entry.method == 0:
        payload = compressed
    elif entry.method == 8:
        payload = zlib.decompress(compressed, -zlib.MAX_WBITS)
    else:
        raise RuntimeError(f"Unsupported compression method {entry.method}")
    if len(payload) != entry.uncompressed_size:
        raise RuntimeError(f"Size mismatch for {entry.name}")
    destination = OUTPUT / ("videos" if entry.name.endswith(".mp4") else "annotations") / entry.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("list", "extract"))
    parser.add_argument("names", nargs="*")
    arguments = parser.parse_args()
    available = {entry.name: entry for entry in entries()}
    if arguments.command == "list":
        for entry in available.values():
            print(f"{entry.compressed_size:>12} {entry.uncompressed_size:>12} {entry.name}")
        return
    if not arguments.names:
        parser.error("extract requires one or more archive paths")
    for name in arguments.names:
        if name not in available:
            raise KeyError(f"Archive does not contain {name}")
        destination = extract(available[name])
        print(f"Extracted {name} -> {destination}")


if __name__ == "__main__":
    main()
