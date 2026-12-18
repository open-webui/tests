"""Merge one or more pytest JUnit XML reports into a single file.

python scripts/merge_junit.py test-results/junit.xml test-results/junit-parallel.xml ...
"""

from __future__ import annotations

import sys
from pathlib import Path
from xml.etree import ElementTree


def merge(output: Path, inputs: list[Path]) -> None:
    existing = [path for path in inputs if path.is_file()]
    if not existing:
        return
    if len(existing) == 1:
        output.write_bytes(existing[0].read_bytes())
        return
    root = ElementTree.Element("testsuites")
    for path in existing:
        parsed = ElementTree.parse(path).getroot()
        if parsed.tag == "testsuites":
            root.extend(list(parsed))
        else:
            root.append(parsed)
    ElementTree.ElementTree(root).write(output, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    merge(Path(sys.argv[1]), [Path(arg) for arg in sys.argv[2:]])
