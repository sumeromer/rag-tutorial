#!/usr/bin/env python3
"""Generate the public slide deck from the local speaker version.

The local file (``*.local.qmd``, git-ignored) holds private speaker scripts in
``::: {.notes}`` fenced divs and a ``data-notes:`` key on the title slide. This
script strips both and writes the public ``*.qmd`` deck that is committed.

Usage:
    python build-public.py                       # default file pair
    python build-public.py path/to/deck.local.qmd
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

DEFAULT_LOCAL = Path(__file__).with_name("2026-05-29-RAG-Tutorial.local.qmd")

# A fenced-div line: three or more colons, optionally followed by attributes.
FENCE_RE = re.compile(r"^\s*(:{3,})(.*)$")


def strip_notes(text: str) -> str:
    """Remove ``::: {.notes}`` divs (with proper nesting) and the YAML
    ``data-notes:`` block from a Quarto/reveal.js deck."""
    out: list[str] = []
    depth = 0  # current fenced-div nesting depth
    notes_depth: int | None = None  # depth at which the active .notes div opened
    in_data_notes = False
    data_notes_indent = 0

    for line in text.splitlines():
        # --- YAML title-slide data-notes block ---
        if in_data_notes:
            # Continuation lines are indented deeper than the key itself.
            if line.strip() == "" or (len(line) - len(line.lstrip())) > data_notes_indent:
                continue
            in_data_notes = False
        m_dn = re.match(r"^(\s*)data-notes:\s*\|", line)
        if m_dn:
            in_data_notes = True
            data_notes_indent = len(m_dn.group(1))
            continue

        # --- fenced divs ---
        m = FENCE_RE.match(line)
        if m:
            has_attrs = m.group(2).strip() != ""
            if has_attrs:  # opening fence
                depth += 1
                if notes_depth is None and ".notes" in m.group(2):
                    notes_depth = depth
                if notes_depth is not None:
                    continue
            else:  # closing fence
                if notes_depth is not None and depth == notes_depth:
                    notes_depth = None
                    depth -= 1
                    continue
                if notes_depth is not None:
                    depth -= 1
                    continue
                depth -= 1
            if notes_depth is not None:
                continue
            out.append(line)
            continue

        if notes_depth is not None:
            continue
        out.append(line)

    # Collapse 3+ blank lines left behind into at most 2.
    result = "\n".join(out)
    result = re.sub(r"\n{3,}", "\n\n", result)
    if not result.endswith("\n"):
        result += "\n"
    return result


def main() -> int:
    local = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LOCAL
    if not local.exists():
        print(f"error: local source not found: {local}", file=sys.stderr)
        return 1
    if ".local" not in local.name:
        print(f"error: expected a *.local.qmd source, got: {local.name}", file=sys.stderr)
        return 1

    public = local.with_name(local.name.replace(".local", ""))
    public.write_text(strip_notes(local.read_text()))
    print(f"wrote public deck: {public.name}  (from {local.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
