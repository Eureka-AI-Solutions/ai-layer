import re
from dataclasses import dataclass, field


@dataclass
class Section:
    title: str
    level: int
    start: int   # char offset in markdown where this section begins
    end: int     # char offset where this section ends (exclusive)
    children: list["Section"] = field(default_factory=list)


# Mis-classified headers. Pure numbers/dates stay: they are legitimate chapter headers.
_FALSE_HEADER_PATTERNS = [
    re.compile(r'^[-—]\s'),               # dialogue: - А що сталося?
    re.compile(r'^\d{1,2}:\d{2}[,\s]'),  # bare timestamp prefix: 09:42, ...
]


def _is_structural_header(title: str) -> bool:
    t = title.strip()
    if not t:
        return False
    for pat in _FALSE_HEADER_PATTERNS:
        if pat.match(t):
            return False
    return True


class MarkdownStructureParser:
    _HEADER_RE = re.compile(r'^(#{1,6})\s+(.+)$', re.MULTILINE)

    def parse(self, text: str) -> list[Section]:
        matches = list(self._HEADER_RE.finditer(text))

        if not matches:
            return [Section(title="Document", level=1, start=0, end=len(text))]

        kept = [
            (len(m.group(1)), m.group(2).strip(), m.start())
            for m in matches
            if _is_structural_header(m.group(2).strip())
        ]
        if not kept:
            return [Section(title="Document", level=1, start=0, end=len(text))]

        # A section runs to the next heading at the same or shallower level, so parents contain children.
        flat: list[Section] = []
        for i, (level, title, start) in enumerate(kept):
            end = len(text)
            for next_level, _, next_start in kept[i + 1:]:
                if next_level <= level:
                    end = next_start
                    break
            flat.append(Section(title=title, level=level, start=start, end=end))

        return self._build_tree(flat)

    def _build_tree(self, flat: list[Section]) -> list[Section]:
        roots: list[Section] = []
        stack: list[Section] = []
        for section in flat:
            while stack and stack[-1].level >= section.level:
                stack.pop()
            if stack:
                stack[-1].children.append(section)
            else:
                roots.append(section)
            stack.append(section)
        return roots

    def section_path(self, roots: list[Section], offset: int) -> str:
        """Return breadcrumb like 'Chapter 1 > Section 1.2' for the section at offset."""
        parts: list[str] = []
        self._walk(roots, offset, parts)
        return " > ".join(parts)

    def _walk(self, sections: list[Section], offset: int, parts: list[str]) -> bool:
        for s in sections:
            if s.start <= offset < s.end:
                parts.append(s.title)
                self._walk(s.children, offset, parts)
                return True
        return False
