"""Draw the two architecture figures in docs/.

- ``architecture.svg``: how it works, drawn as two metro lines that meet at Postgres.
- ``deployment.svg``: where it runs, on a Proxmox host.

Run ``uv run python scripts/draw_architecture.py`` after a phase changes the picture:
edit the stations below (a phase tag becomes part of the step) and regenerate.
Standard library only; colours follow the interactive map in docs/mapa/.
"""

from dataclasses import dataclass, field
from html import escape
from pathlib import Path

DOCS = Path(__file__).parents[1] / "docs"
FONT = "Figtree, 'Segoe UI', system-ui, -apple-system, Helvetica, Arial, sans-serif"

STYLE = """
svg{--bg:#ffffff;--ink:#0d0f12;--mut:#5a6170;--rule:#d3d8df;--panel:#f4f6f9;
--blue:#0a5cff;--red:#e6261f;--green:#00a05a;--amber:#d99a00}
@media (prefers-color-scheme:dark){svg{--bg:#0e1116;--ink:#eef1f5;--mut:#9ba4b3;
--rule:#343a45;--panel:#161a21;--blue:#4a86ff;--red:#ff4b42;--green:#25c27c;--amber:#ffb400}}
"""
CLASSES = """
.bg{fill:var(--bg)}.panel{fill:var(--panel)}.t{fill:var(--ink)}.m{fill:var(--mut)}
.tb{fill:var(--blue)}.tr{fill:var(--red)}.tg{fill:var(--green)}.ta{fill:var(--amber)}
.s{fill:none;stroke-width:2}.si{stroke:var(--ink)}.sm{stroke:var(--mut)}.sq{stroke:var(--rule)}
.sb{stroke:var(--blue)}.sr{stroke:var(--red)}.sa{stroke:var(--amber)}.sg{stroke:var(--green)}
.d{stroke-dasharray:5 4}.w8{stroke-width:8;stroke-linecap:round}.w15{stroke-width:1.5}
.fi{fill:var(--ink)}.fm{fill:var(--mut)}.fb{fill:var(--blue)}.fr{fill:var(--red)}
.fa{fill:var(--amber)}.fg{fill:var(--green)}
.h{font-size:15px;font-weight:800}.l{font-size:17px;font-weight:800}.x{font-size:12.5px}
.c{font-size:11.5px}.b{font-weight:700}.n{font-size:14px;font-weight:800;fill:var(--bg)}
.halo{paint-order:stroke;stroke:var(--bg);stroke-width:6px;stroke-linejoin:round}
"""


# --- primitives ----------------------------------------------------------------------


def text(x: float, y: float, content: str, css: str, anchor: str = "start") -> str:
    return f'<text x="{x}" y="{y}" class="{css}" text-anchor="{anchor}">{escape(content)}</text>'


def heading(x: float, y: float, title: str, css: str, note: str) -> str:
    """A bold title followed by a muted note on the same baseline."""
    return (
        f'<text x="{x}" y="{y}"><tspan class="{css}">{escape(title)}</tspan>'
        f'<tspan class="x m" dx="12">{escape(note)}</tspan></text>'
    )


def rect(x: float, y: float, w: float, h: float, css: str, rx: float = 8) -> str:
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" class="{css}"/>'


def card(x: float, y: float, w: float, h: float, stroke: str = "sq", rx: float = 10) -> str:
    """A filled panel with a fine outline."""
    return rect(x, y, w, h, "panel", rx) + rect(x, y, w, h, f"s w15 {stroke}", rx)


def line(x1: float, y1: float, x2: float, y2: float, css: str = "s sm") -> str:
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="{css}"/>'


def arrow(points: list[tuple[float, float]], colour: str, dashed: bool = False) -> str:
    path = " ".join(f"{x},{y}" for x, y in points)
    dash = " d" if dashed else ""
    return f'<polyline points="{path}" class="s s{colour}{dash}" marker-end="url(#a{colour})"/>'


def on_line(x: float, y: float, content: str, css: str) -> str:
    """A label over a line, with the background drawn around its letters."""
    return text(x, y, content, f"{css} halo", "middle")


def circle(cx: float, cy: float, r: float, css: str) -> str:
    return f'<circle cx="{cx}" cy="{cy}" r="{r}" class="{css}"/>'


def scaled(x: float, y: float, factor: float, content: str) -> str:
    return f'<g transform="translate({x} {y}) scale({factor})">{content}</g>'


def markers() -> str:
    return (
        "<defs>"
        + "".join(
            f'<marker id="a{c}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" '
            f'markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M0,0L10,5L0,10z" class="f{c}"/></marker>'
            for c in "ibrmag"
        )
        + "</defs>"
    )


def document(width: int, height: int, label: str, body: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{escape(label)}" font-family="{escape(FONT)}">'
        f"<style>{STYLE}{CLASSES}</style>{markers()}"
        f'<rect width="{width}" height="{height}" class="bg"/>' + "".join(body) + "</svg>\n"
    )


# --- icons, drawn at the origin -------------------------------------------------------


def notes_icon() -> str:
    """A small stack of pages, about 30 by 35."""
    return (
        rect(6, 0, 24, 30, "panel", 3)
        + rect(6, 0, 24, 30, "s sm", 3)
        + rect(0, 5, 24, 30, "bg", 3)
        + rect(0, 5, 24, 30, "s si", 3)
        + "".join(line(5, 13 + i * 6, 19, 13 + i * 6, "s si") for i in range(3))
    )


def bubble_icon() -> str:
    """A speech bubble with a question mark, about 32 by 31."""
    shape = "M4,0h24q4,0 4,4v16q0,4 -4,4h-16l-8,7v-7q-4,0 -4,-4v-16q0,-4 4,-4z"
    return f'<path d="{shape}" class="bg"/><path d="{shape}" class="s si"/>' + text(
        16, 17, "?", "x b t", "middle"
    )


def answer_icon() -> str:
    """A page with a citation marker, about 26 by 32."""
    return (
        rect(0, 0, 26, 32, "bg", 3)
        + rect(0, 0, 26, 32, "s si", 3)
        + line(5, 9, 21, 9, "s si")
        + line(5, 15, 16, 15, "s si")
        + text(13, 27, "[1]", "c b tr", "middle")
    )


def chip_icon() -> str:
    """A processor, about 24 by 32: the model runs locally."""
    pins = "".join(
        line(6 + i * 6, 0, 6 + i * 6, 4, "s sm") + line(6 + i * 6, 28, 6 + i * 6, 32, "s sm")
        for i in range(3)
    )
    return pins + rect(0, 4, 24, 24, "bg", 3) + rect(0, 4, 24, 24, "s si", 3)


def cloud(x: float, y: float, w: float, h: float, stroke: float = 4) -> str:
    """An outlined cloud: thick strokes behind, the same shapes filled on top."""
    circles = [
        (x + w * 0.30, y + h * 0.55, h * 0.30),
        (x + w * 0.52, y + h * 0.40, h * 0.38),
        (x + w * 0.73, y + h * 0.57, h * 0.27),
    ]
    bx, by, bw, bh = x + w * 0.12, y + h * 0.55, w * 0.76, h * 0.40

    def shapes(css: str, extra: str = "") -> str:
        drawn = "".join(
            f'<circle cx="{cx}" cy="{cy}" r="{r}" class="{css}"{extra}/>' for cx, cy, r in circles
        )
        return drawn + (
            f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="{bh / 2}" '
            f'class="{css}"{extra}/>'
        )

    return shapes("s si", f' style="stroke-width:{stroke}"') + shapes("panel")


def cylinder(x: float, y: float, w: float, h: float, stroke: str = "si") -> str:
    """A database drum."""
    ry = w * 0.18
    body = f"M{x},{y + ry}v{h - 2 * ry}a{w / 2},{ry} 0 0 0 {w},0v{-(h - 2 * ry)}"
    top = f'<ellipse cx="{x + w / 2}" cy="{y + ry}" rx="{w / 2}" ry="{ry}"'
    return (
        f'<path d="{body}z" class="panel"/><path d="{body}" class="s {stroke}"/>'
        f'{top} class="panel"/>{top} class="s {stroke}"/>'
    )


ICONS = {
    "notes": (notes_icon, 30, 35),
    "bubble": (bubble_icon, 32, 31),
    "answer": (answer_icon, 26, 32),
}


# --- tags: small labels inside a card -------------------------------------------------


@dataclass(frozen=True)
class Tag:
    label: str
    kind: str  # "next" for a later phase, "local" for Ollama, "cloud" for the Anthropic API

    @property
    def width(self) -> float:
        icon = 22 if self.kind in ("local", "cloud") else 0
        return len(self.label) * 7.0 + 20 + icon  # generous, so wider fallback fonts still fit


def tag(x: float, y: float, item: Tag) -> str:
    h = 24
    if item.kind == "next":
        return (
            rect(x, y, item.width, h, "bg", 12)
            + rect(x, y, item.width, h, "s w15 sg d", 12)
            + text(x + item.width / 2, y + 16.5, item.label, "c b tg", "middle")
        )
    icon = (
        scaled(x + 9, y + 4, 0.5, chip_icon())
        if item.kind == "local"
        else cloud(x + 5, y + 3, 24, 17, stroke=2.5)
    )
    return (
        rect(x, y, item.width, h, "bg", 12)
        + rect(x, y, item.width, h, "s w15 sq", 12)
        + icon
        + text(x + 31, y + 16.5, item.label, "c b t")
    )


def tag_rows(items: list[Tag], max_width: float) -> list[list[Tag]]:
    """Flow tags into rows that fit ``max_width``."""
    rows: list[list[Tag]] = []
    for item in items:
        if rows and sum(t.width + 6 for t in rows[-1]) + item.width <= max_width:
            rows[-1].append(item)
        else:
            rows.append([item])
    return rows


# --- figure 1: how it works -----------------------------------------------------------


@dataclass(frozen=True)
class Station:
    title: str
    how: tuple[str, ...]
    code: str = ""
    number: str = ""  # "1".."4" for steps; empty for the ends of the line
    icon: str = ""
    tags: tuple[Tag, ...] = field(default=())


OLLAMA = Tag("Ollama", "local")
INGESTION = [
    Station("Your notes", ("Markdown, Obsidian", "RAG_CORPUS_PATHS"), icon="notes"),
    Station("Read", ("frontmatter, tags, links", "skips unchanged notes"), "notes.py", "1"),
    Station(
        "Split",
        ("one chunk per section", "long ones cut on paragraphs"),
        "chunking.py",
        "2",
        tags=(Tag("P5 add context", "next"),),
    ),
    Station("Embed", ("text to 1024 numbers", "in batches of 32"), "embed.py", "3", tags=(OLLAMA,)),
    Station("Save", ("one transaction per note", "drops deleted notes"), "store.py", "4"),
]
QUERY = [
    Station("Your question", ("rag ask", "rag search"), icon="bubble"),
    Station(
        "Embed question",
        ("same model, plus a", "search instruction"),
        "embed.py",
        "1",
        tags=(OLLAMA,),
    ),
    Station(
        "Find best",
        ("words and vectors, 30 each", "fused, reranked to 6"),
        "pipeline.py",
        "2",
        tags=(Tag("reranker", "local"),),
    ),
    Station(
        "Claude answers",
        ("only from those chunks", "skipped if none fits"),
        "answer.py",
        "3",
        tags=(Tag("Anthropic API", "cloud"),),
    ),
    Station("Answer", ("text with [1] [2]", "and its sources"), "render.py", icon="answer"),
]

MARGIN, PITCH, CARD_W = 32, 234, 202
CARD_DROP = 30  # the cards hang this far below the line, under their station
WIDTH = MARGIN * 2 + PITCH * 4 + CARD_W


def column_x(column: int) -> float:
    return MARGIN + column * PITCH


def card_height(station: Station) -> float:
    rows = len(tag_rows(list(station.tags), CARD_W - 20))
    return 88 + (rows * 30 + 4 if rows else 0)


def row_height(stations: list[Station]) -> float:
    return max(card_height(station) for station in stations)


def station_card(station: Station, column: int, rail: float, height: float, colour: str) -> str:
    x, centre = column_x(column), column_x(column) + CARD_W / 2
    top = rail + CARD_DROP
    parts = [card(x, top, CARD_W, height)]
    parts.append(text(centre, top + 25, station.title, "h t", "middle"))
    lines = [(content, "x t") for content in station.how]
    lines.append((station.code, "c m"))
    for index, (content, css) in enumerate(lines):
        parts.append(text(centre, top + 47 + index * 18, content, css, "middle"))
    for row_index, row in enumerate(tag_rows(list(station.tags), CARD_W - 20)):
        row_width = sum(item.width for item in row) + 6 * (len(row) - 1)
        tag_x = centre - row_width / 2
        for item in row:
            parts.append(tag(tag_x, top + 96 + row_index * 30, item))
            tag_x += item.width + 6
    parts.append(station_marker(station, centre, rail, colour))
    return "".join(parts)


def station_marker(station: Station, cx: float, cy: float, colour: str) -> str:
    """A numbered stop, or a ringed end of the line holding an icon."""
    if station.number:
        return (
            circle(cx, cy, 17, "bg")
            + circle(cx, cy, 14, f"f{colour}")
            + text(cx, cy + 5, station.number, "n", "middle")
        )
    draw, w, h = ICONS[station.icon]
    factor = 0.62
    return (
        circle(cx, cy, 22, "bg")
        + f'<circle cx="{cx}" cy="{cy}" r="20" class="s s{colour}" style="stroke-width:5"/>'
        + scaled(cx - w * factor / 2, cy - h * factor / 2, factor, draw())
    )


def metro_line(stations: list[Station], rail: float, colour: str) -> list[str]:
    """Stations on a thick line, each with its card hanging below it."""
    height = row_height(stations)
    first, last = column_x(0) + CARD_W / 2, column_x(len(stations) - 1) + CARD_W / 2
    parts = [line(first, rail, last, rail, f"s s{colour} w8")]
    parts += [
        station_card(station, column, rail, height, colour)
        for column, station in enumerate(stations)
    ]
    return parts


def database_band(top: float, height: float, ingest_bottom: float, query_top: float) -> list[str]:
    chips = [
        (2, "chunks + vectors", "vector(1024), HNSW", False),
        (3, "full-text index", "tsvector, GIN", False),
        (4, "documents", "one row per note", False),
    ]
    width = WIDTH - 2 * MARGIN
    parts = [
        rect(MARGIN, top, width, height, "panel", 14),
        rect(MARGIN, top, width, height, "s si", 14),
        cylinder(MARGIN + 22, top + 15, 40, 52),
        text(MARGIN + 80, top + 37, "PostgreSQL 17 + pgvector", "l t"),
        text(MARGIN + 80, top + 59, "notes, chunks and vectors in one database", "x m"),
    ]
    for column, title, detail, planned in chips:
        x = column_x(column) + 6
        stroke = "s w15 sg d" if planned else "s w15 sq"
        parts += [
            rect(x, top + 14, CARD_W - 12, 54, "bg", 8),
            rect(x, top + 14, CARD_W - 12, 54, stroke, 8),
            text(
                x + (CARD_W - 12) / 2, top + 36, title, "x b tg" if planned else "x b t", "middle"
            ),
            text(x + (CARD_W - 12) / 2, top + 55, detail, "x b tg" if planned else "x m", "middle"),
        ]
    save_x = column_x(4) + CARD_W / 2
    search_x = column_x(2) + CARD_W / 2
    parts += [
        arrow([(save_x, ingest_bottom), (save_x, top - 3)], "b"),
        on_line(save_x + 34, (ingest_bottom + top) / 2 + 4, "writes", "x b tb"),
        arrow([(search_x, top + height), (search_x, query_top - 20)], "r"),
        on_line(search_x + 30, (top + height + query_top) / 2 + 2, "reads", "x b tr"),
    ]
    return parts


def eval_bracket(y: float) -> list[str]:
    left, right = column_x(1) + 8, column_x(2) + CARD_W - 8
    centre = (left + right) / 2
    return [
        f'<polyline points="{left},{y} {left},{y + 10} {right},{y + 10} {right},{y}" '
        'class="s sa"/>',
        line(centre, y + 10, centre, y + 18, "s sa"),
        text(centre, y + 36, "rag eval scores these two steps", "x b ta", "middle"),
        text(centre, y + 53, "with the golden set, for free", "c m", "middle"),
    ]


def how_it_works() -> str:
    ingest_top = 92
    ingest_bottom = ingest_top + CARD_DROP + row_height(INGESTION)
    db_top, db_height = ingest_bottom + 44, 82
    query_top = db_top + db_height + 82
    query_bottom = query_top + CARD_DROP + row_height(QUERY)
    body = [
        heading(MARGIN, 40, "Ingestion", "l tb", "rag ingest: your notes become searchable"),
        *metro_line(INGESTION, ingest_top, "b"),
        *database_band(db_top, db_height, ingest_bottom, query_top),
        heading(MARGIN, query_top - 44, "Query", "l tr", "rag ask: a question gets a cited answer"),
        *metro_line(QUERY, query_top, "r"),
        *eval_bracket(query_bottom + 14),
    ]
    label = (
        "How the RAG works, as two lines that meet at PostgreSQL. Ingestion: notes are read, "
        "split into one chunk per section, embedded by a local Ollama model and saved with "
        "pgvector and a full-text index. Query: the question is embedded by the same model, "
        "keyword and vector search each return 30 chunks, Reciprocal Rank Fusion merges them "
        "and a local cross-encoder keeps the best 6. Claude answers only from them, citing "
        "each claim, and is not called when no chunk fits. Green dashed tags mark later phases."
    )
    return document(WIDTH, int(query_bottom + 84), label, body)


# --- figure 2: where it runs ----------------------------------------------------------


def box(
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[tuple[str, str]],
    stroke: str = "sq",
) -> list[str]:
    parts = [card(x, y, w, h, stroke), text(x + 16, y + 28, title, "h t")]
    parts += [text(x + 16, y + 49 + i * 17, content, css) for i, (content, css) in enumerate(lines)]
    return parts


def zone(x: float, w: float, title: str, css: str, top: float = 62, h: float = 446) -> list[str]:
    return [rect(x, top, w, h, css, 16), text(x + 18, top + 32, title, "l t")]


def where_it_runs() -> str:
    width = WIDTH
    app = (566, 236, 186, 92)
    notes = (344, 236, 170, 92)
    browser = (48, 352, 214, 92)
    ollama = (566, 132, 186, 64)
    db = (599, 352, 120, 82)
    row = 282  # the shared middle of the notes, app and cloud row
    body = [
        heading(MARGIN, 40, "Where it runs", "l t", "one VM on a Proxmox host"),
        *zone(MARGIN, 246, "Your computer", "s w15 sq"),
        *zone(302, 600, "Proxmox VE host", "s si"),
        *zone(932, width - MARGIN - 932, "Internet", "s w15 sq d"),
        rect(324, 108, 556, 336, "s sb", 12),
        text(342, 136, "VM: rag", "h tb"),
        text(342, 154, "Docker Compose", "x m"),
        # your computer
        *box(48, 236, 214, 92, "Obsidian", [("where you write", "x m")]),
        scaled(214, 252, 0.9, notes_icon()),
        *box(*browser, "Browser or terminal", [("ask, search, read", "x m"), ("the trace", "x m")]),
        # inside the VM
        *box(*notes, "Notes folder", [("read-only copy", "x m")]),
        *box(
            *app, "rag app", [("api :8000 + worker", "x t"), ("P6: api and worker", "x b tg")], "sb"
        ),
        *box(*ollama, "Ollama", [("embeddings on CPU", "c m")]),
        scaled(ollama[0] + 146, ollama[1] + 16, 1, chip_icon()),
        cylinder(*db, "si"),
        text(db[0] + db[2] / 2, db[1] + 54, "Postgres", "x b t", "middle"),
        text(db[0] + db[2] / 2, db[1] + 69, "+ pgvector", "c m", "middle"),
        # backups
        line(db[0] + db[2] / 2, 444, db[0] + db[2] / 2, 456, "s sm d"),
        rect(324, 456, 556, 36, "s w15 sq d", 8),
        text(602, 479, "Proxmox Backup Server: nightly snapshot of the VM", "x m", "middle"),
        # the internet
        cloud(960, 226, 198, 108),
        text(1059, 294, "Anthropic API", "x b t", "middle"),
        text(1059, 311, "Claude", "c m", "middle"),
        text(1059, 372, "Only the passages used", "c m", "middle"),
        text(1059, 388, "for one answer leave", "c m", "middle"),
        text(1059, 404, "your network.", "c m", "middle"),
        # ingestion path, blue
        arrow([(262, row), (341, row)], "b"),
        on_line(302, row - 12, "sync", "c b tb"),
        on_line(302, row + 22, "Syncthing or git", "c m"),
        arrow([(514, row), (563, row)], "b"),
        on_line(540, row - 12, "reads", "c b tb"),
        # shared services, ink
        arrow([(659, 236), (659, 199)], "i"),
        on_line(704, 220, "embeds", "c b t"),
        arrow([(659, 328), (659, 353)], "i"),
        on_line(714, 346, "reads, writes", "c b t"),
        # question path, red
        arrow([(262, 398), (540, 398), (540, 310), (563, 310)], "r"),
        on_line(404, 388, "home network only", "c b tr"),
        arrow([(752, row), (972, row)], "r"),
        on_line(862, row - 12, "6 passages + question", "c b tr"),
        on_line(862, row + 22, "HTTPS, outbound only", "c m"),
    ]
    label = (
        "Where it runs: notes written in Obsidian are synced to a read-only folder in a VM on "
        "a Proxmox host. In that VM, Docker Compose runs the rag app, Ollama and Postgres with "
        "pgvector. Questions come from the home network only, and only the passages used for "
        "an answer go to the Anthropic API over HTTPS. Proxmox Backup Server snapshots the VM."
    )
    return document(width, 530, label, body)


if __name__ == "__main__":
    for name, figure in (("architecture.svg", how_it_works()), ("deployment.svg", where_it_runs())):
        (DOCS / name).write_text(figure, encoding="utf-8")
        print(f"wrote docs/{name}")
