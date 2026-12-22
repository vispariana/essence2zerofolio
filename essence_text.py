"""Build ZeroFolio input texts: Essence spec + each instance's params, with `$` comments removed."""

import json
from collections.abc import Iterator
from pathlib import Path


def strip_comments(text: str) -> str:
    """Remove Essence `$` comments, both whole-line and end-of-line.

    Essence has no string literals, so a `$` always starts a comment that runs to the
    end of the line. Lines that are only a comment are dropped; code before an
    end-of-line comment is kept with trailing whitespace removed. Lines without `$`
    are kept byte-for-byte, so comment-free text comes back unchanged.
    """
    if "$" not in text:
        return text
    kept = []
    for line in text.splitlines():
        if "$" in line:
            line = line[: line.index("$")].rstrip()
            if not line.strip():
                continue
        kept.append(line)
    return "\n".join(kept) + ("\n" if text.endswith("\n") else "")


def read_essence(path: Path) -> str:
    """Read an Essence spec with comments removed."""
    return strip_comments(path.read_text()).strip() + "\n"


def iter_instance_texts(
    essence_path: Path, dataset_path: Path
) -> Iterator[tuple[int, str]]:
    """Yield (record index in the dataset JSON, essence spec + instance params text)."""
    spec = read_essence(essence_path)
    records = json.loads(dataset_path.read_text())
    for idx, record in enumerate(records):
        yield idx, spec + "\n" + strip_comments(record["instance_value"])
