"""Natural long texts for the long-document question test (evaluation/long_doc_questions.py, 2026-12-28).

Our data has no natural held-out document longer than 256k tokens (each source's held-out shard totals 2.2-2.9M
tokens), so the 2M-10M test needs documents from outside the training sources. Every text here is one publication,
published after mid-2026 (after every training source's snapshot, and after every reference model's release), or a
Project Gutenberg work released after the Common Pile's snapshot (June 2025). Each fetcher writes DIR/<id>.txt (plain
text) and DIR/<id>.meta.json (title, source, licence, dates, every raw file fetched with its SHA-256); raw files are
cached under DIR/raw/ so a rerun fetches nothing.

  hansard    UK Parliament debates from ParlParse's XML (the files TheyWorkForYou serves; the same source as the
             Common Pile's UK Hansard): one House or several (day by day), the latest version of each sitting day, speeches in order with
             the speaker's name, headings kept, division lists dropped. Open Parliament Licence v3.0.
  crec       US Congressional Record, one section (Senate, House, Extensions) or all of each daily issue in a date
             range (all: the three sections of each issue in the printed order), the issue's granules in page order (govinfo's MODS lists them; each granule is GPO's plain text in <pre>):
             page markers and the online-edition header dropped, the fixed-width lines joined into paragraphs.
             A work of the US government: public domain (17 U.S.C. 105).
  gutenberg  Project Gutenberg ebooks (the volumes of one work, in order), the PG header and licence footer removed.
             Public domain in the USA.
  tokenize   <id>.txt -> <id>.npy: SmolLM2 token ids (uint16), <|endoftext|> first and nowhere else; the token count
             goes into <id>.meta.json.

  uv run python scripts/build_long_doc_texts.py hansard --house commons --start 2026-07-01 --end 2026-12-31 \\
      --id commons_2026h2 --out DIR
  uv run python scripts/build_long_doc_texts.py crec --section senate --start 2026-07-01 --end 2026-12-31 \\
      --id crec_senate_2026h2 --out DIR
  uv run python scripts/build_long_doc_texts.py gutenberg --ids 76599,78332 --id herzen_past_thoughts --out DIR
  uv run python scripts/build_long_doc_texts.py tokenize --out DIR --tokenizer CHECKPOINT_OR_TOKENIZER_DIR
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import html
import json
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

UA = "Mozilla/5.0 (research text collection; long-document evaluation)"
TWFY = "https://www.theyworkforyou.com/pwdata/scrapedxml"
HOUSES = {"commons": ("debates", "debates", "House of Commons"), "lords": ("lordspages", "daylord", "House of Lords"),
          "westminster_hall": ("westminhall", "westminster", "Westminster Hall"),
          "scottish_parliament": ("sp", "sp", "Scottish Parliament")}
LICENCES = {
    "hansard": "Open Parliament Licence v3.0 (Parliamentary copyright; "
               "https://www.parliament.uk/site-information/copyright-parliament/open-parliament-licence/)",
    "crec": "Public domain: a work of the United States Government (17 U.S.C. 105)",
    "gutenberg": "Public domain in the USA (Project Gutenberg; the PG trademark and licence text removed)",
}


def log(*a) -> None:
    print(f"[{dt.datetime.now(dt.timezone.utc):%H:%M:%S}]", *a, file=sys.stderr, flush=True)


def fetch(url: str, cache: Path, tries: int = 5) -> bytes | None:
    """The bytes at `url`, cached at `cache`; None for a 404 (a day without a sitting)."""
    if cache.exists():
        return cache.read_bytes()
    miss = cache.with_suffix(cache.suffix + ".404")
    if miss.exists():
        return None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(cache.suffix + ".part")
            tmp.write_bytes(data)
            tmp.rename(cache)
            return data
        except urllib.error.HTTPError as e:
            if e.code == 404:
                miss.parent.mkdir(parents=True, exist_ok=True)
                miss.touch()
                return None
            if k == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if k == tries - 1:
                raise
        time.sleep(2 ** k)
    return None


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def days(start: str, end: str):
    d, e = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    while d <= e:
        yield d
        d += dt.timedelta(days=1)


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------- Hansard (ParlParse XML)
def hansard_listing(folder: str, prefix: str, raw: Path, year: int) -> dict[str, str]:
    """date -> the file name of that day's latest version (the highest suffix letter)."""
    page = fetch(f"{TWFY}/{folder}/", raw / f"listing_{folder}_{dt.date.today():%Y%m%d}.html").decode("utf-8", "replace")
    best: dict[str, str] = {}
    for name in sorted(set(re.findall(rf"{prefix}({year}-\d\d-\d\d)([a-z])\.xml", page))):
        day, ver = name
        best[day] = max(best.get(day, ""), ver)
    return {d: f"{prefix}{d}{v}.xml" for d, v in best.items()}


def hansard_day(xml: bytes, house: str, day: dt.date) -> str:
    if b"<!ENTITY" in xml or b"<!DOCTYPE" in xml:  # ParlParse files declare none; refuse entity tricks
        raise ValueError(f"{house} {day}: the XML declares entities or a DOCTYPE")
    root = ET.fromstring(xml)
    out = [f"{house}, {day:%A} {day.day} {day:%B %Y}"]
    for el in root:
        tag = el.tag
        if tag in ("major-heading", "minor-heading", "oral-heading"):
            t = clean("".join(el.itertext()))
            if t:
                out.append(t)
        elif tag == "speech":
            paras = [clean("".join(p.itertext())) for p in el.findall("p")]
            paras = [p for p in paras if p]
            if not paras:
                continue
            who = el.get("speakername")
            if who:
                paras[0] = f"{clean(who)}: {paras[0]}"
            out.append("\n".join(paras))
        # divisions (lists of members' names), member lists and the rest are not running text: dropped
    return "\n\n".join(out)


def run_hansard(a) -> None:
    """One House, or several (comma-separated: each sitting day's debates of every House in turn, day by day)."""
    houses = a.house.split(",")
    want = []                                                   # (day, house order, folder, file, house name)
    for hi, h in enumerate(houses):
        folder, prefix, house = HOUSES[h]
        raw = Path(a.out) / "raw" / "hansard" / folder
        files = {}
        for year in sorted({d.year for d in days(a.start, a.end)}):
            files.update(hansard_listing(folder, prefix, raw, year))
        want += [(d, hi, folder, files[d.isoformat()], house) for d in days(a.start, a.end) if d.isoformat() in files]
    want.sort(key=lambda x: (x[0], x[1]))
    names = " and ".join(HOUSES[h][2] for h in houses)
    log(f"{names}: {len(want)} sitting days from {a.start} to {a.end}")
    parts, fetched = [], []
    for d, _, folder, name, house in want:
        data = fetch(f"{TWFY}/{folder}/{name}", Path(a.out) / "raw" / "hansard" / folder / name)
        if data is None:
            continue
        parts.append(hansard_day(data, house, d))
        fetched.append({"file": f"{TWFY}/{folder}/{name}", "sha256": sha(data), "date": d.isoformat()})
    text = "\n\n".join(parts) + "\n"
    write_text(a, text, {
        "title": f"{names} debates (Hansard), {want[0][0]} to {want[-1][0]}",
        "kind": "parliamentary debates", "source": "hansard", "publisher": "UK Parliament (via mySociety ParlParse XML)",
        "published_from": want[0][0].isoformat(), "published_to": want[-1][0].isoformat(),
        "licence": LICENCES["hansard"], "raw_files": fetched})


# ---------------------------------------------------------------- Congressional Record (govinfo)
GOV = "https://www.govinfo.gov"


SECTIONS = {"S": "Senate", "H": "House", "E": "Extensions"}      # the daily issue's printed order


def granule_key(g: str):
    m = re.search(r"Pg([A-Z])(\d+)(?:-(\d+))?$", g)
    return ("SHE".index(m.group(1)), int(m.group(2)), int(m.group(3) or 0))


def crec_text(page: bytes) -> str:
    m = re.search(rb"<pre>(.*?)</pre>", page, re.S)
    body = html.unescape(re.sub(r"<[^>]+>", "", (m.group(1) if m else page).decode("utf-8", "replace")))
    lines = []
    for ln in body.split("\n"):
        if re.match(r"^\s*\[(Congressional Record Volume|Senate\]|House of Representatives\]|Extensions of Remarks\]|"
                    r"Daily Digest\]|Page [SHED]\d+|\[Page [SHED]\d+)", ln) or ln.startswith("From the Congressional Record Online"):
            continue
        lines.append(ln.rstrip())
    # paragraphs: a blank line or a line indented by two or more spaces starts one; other lines continue it
    paras, cur = [], []
    for ln in lines:
        if not ln.strip():
            if cur:
                paras.append(" ".join(cur))
                cur = []
        elif ln.startswith("  ") and cur:
            paras.append(" ".join(cur))
            cur = [ln.strip()]
        else:
            cur.append(ln.strip())
    if cur:
        paras.append(" ".join(cur))
    paras = [clean(p) for p in paras if clean(p) and not re.fullmatch(r"_+", clean(p))]
    return "\n".join(paras)


def run_crec(a) -> None:
    letters = {"senate": "S", "house": "H", "extensions": "E", "all": "SHE"}[a.section]
    raw = Path(a.out) / "raw" / "crec"
    parts, fetched, sitting = [], [], []
    for d in days(a.start, a.end):
        pkg = f"CREC-{d.isoformat()}"
        mods = fetch(f"{GOV}/metadata/pkg/{pkg}/mods.xml", raw / pkg / "mods.xml")
        if mods is None:
            continue
        grans = sorted(set(re.findall(rf"{pkg}-pt\d+-Pg[{letters}]\d+(?:-\d+)?", mods.decode("utf-8", "replace"))),
                       key=granule_key)
        if not grans:
            continue

        def one(g):
            return g, fetch(f"{GOV}/content/pkg/{pkg}/html/{g}.htm", raw / pkg / f"{g}.htm")

        with cf.ThreadPoolExecutor(max_workers=a.threads) as ex:
            pages = dict(ex.map(one, grans))
        day_parts: dict = {}
        for g in grans:
            if pages[g] is None:
                continue
            t = crec_text(pages[g])
            if t:
                day_parts.setdefault(granule_key(g)[0], []).append(t)
            fetched.append({"file": f"{GOV}/content/pkg/{pkg}/html/{g}.htm", "sha256": sha(pages[g])})
        if day_parts:
            sitting.append(d)
            for k in sorted(day_parts):
                parts.append(f"Congressional Record, {SECTIONS['SHE'[k]]}, {d:%A}, {d:%B} {d.day}, {d.year}\n\n"
                             + "\n\n".join(day_parts[k]))
        log(f"{pkg}: {len(grans)} {a.section} granules, {sum(len(p) for p in parts) / 1e6:.1f}M characters so far")
    write_text(a, "\n\n".join(parts) + "\n", {
        "title": f"Congressional Record, Volume {sitting[0].year - 1854}, "
                 f"{'all sections (Senate, House, Extensions of Remarks)' if a.section == 'all' else a.section.title() + ' section'}, "
                 f"{sitting[0]} to {sitting[-1]}",
        "kind": "parliamentary debates", "source": "crec", "publisher": "US Government Publishing Office (govinfo)",
        "published_from": sitting[0].isoformat(), "published_to": sitting[-1].isoformat(),
        "licence": LICENCES["crec"], "raw_files": fetched})


# ---------------------------------------------------------------- Project Gutenberg
def pg_body(txt: str) -> str:
    s = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n", txt, re.I)
    e = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK", txt, re.I)
    body = txt[s.end() if s else 0:e.start() if e else len(txt)]
    return body.replace("\r\n", "\n").strip()


def run_gutenberg(a) -> None:
    raw = Path(a.out) / "raw" / "gutenberg"
    parts, fetched = [], []
    for i in [int(x) for x in a.ids.split(",")]:
        url = f"https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt"
        data = fetch(url, raw / f"pg{i}.txt")
        if data is None:
            raise SystemExit(f"no text for ebook {i}")
        parts.append(pg_body(data.decode("utf-8", "replace")))
        fetched.append({"file": url, "sha256": sha(data), "ebook": i})
    write_text(a, "\n\n\n".join(parts) + "\n", {
        "title": a.title or f"Project Gutenberg ebooks {a.ids}", "kind": "book", "source": "gutenberg",
        "publisher": "Project Gutenberg", "published_from": a.released or "", "published_to": a.released or "",
        "licence": LICENCES["gutenberg"], "raw_files": fetched})


def write_text(a, text: str, meta: dict) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.id}.txt").write_text(text, encoding="utf-8")
    meta = {"id": a.id, **meta, "characters": len(text), "words": len(text.split()),
            "text_sha256": sha(text.encode("utf-8")), "built_utc": f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ}"}
    (out / f"{a.id}.meta.json").write_text(json.dumps(meta, indent=1))
    log(f"{a.id}: {meta['characters'] / 1e6:.1f}M characters, {meta['words'] / 1e6:.2f}M words, "
        f"{len(meta['raw_files'])} raw files")


# ---------------------------------------------------------------- tokenize
def encode_long(tok, text: str, piece: int = 1 << 20) -> list[int]:
    """Token ids of a long text, encoded in pieces cut right after a blank line (so a newline run is never split)."""
    ids, i = [], 0
    while i < len(text):
        j = min(len(text), i + piece)
        if j < len(text):
            k = text.find("\n\n", j)
            j = len(text) if k < 0 else k + 2
            while j < len(text) and text[j] == "\n":
                j += 1
        ids += tok(text[i:j], add_special_tokens=False)["input_ids"]
        i = j
    return ids


def run_tokenize(a) -> None:
    import numpy as np
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    for meta_f in sorted(Path(a.out).glob("*.meta.json")):
        meta = json.loads(meta_f.read_text())
        npy = Path(a.out) / f"{meta['id']}.npy"
        if npy.exists() and not a.force:
            continue
        text = (Path(a.out) / f"{meta['id']}.txt").read_text(encoding="utf-8")
        ids = [t for t in encode_long(tok, text) if t != eot]
        arr = np.asarray([eot] + ids, dtype=np.uint16)
        np.save(npy, arr)
        meta.update(tokens=int(arr.size), tokenizer="HuggingFaceTB/SmolLM2-135M (49,152 ids)",
                    chars_per_token=round(len(text) / max(1, arr.size), 3))
        meta_f.write_text(json.dumps(meta, indent=1))
        log(f"{meta['id']}: {arr.size:,} tokens")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hansard")
    h.add_argument("--house", required=True, help=f"one of {sorted(HOUSES)}, or several comma-separated (day by day)")
    c = sub.add_parser("crec")
    c.add_argument("--section", choices=("senate", "house", "extensions", "all"), required=True)
    c.add_argument("--threads", type=int, default=3)
    g = sub.add_parser("gutenberg")
    g.add_argument("--ids", required=True, help="ebook numbers, the volumes in order")
    g.add_argument("--title", default="")
    g.add_argument("--released", default="", help="PG release date(s), for the manifest")
    for p in (h, c):
        p.add_argument("--start", required=True)
        p.add_argument("--end", required=True)
    for p in (h, c, g):
        p.add_argument("--id", required=True)
        p.add_argument("--out", required=True)
    t = sub.add_parser("tokenize")
    t.add_argument("--out", required=True)
    t.add_argument("--tokenizer", required=True)
    t.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"hansard": run_hansard, "crec": run_crec, "gutenberg": run_gutenberg, "tokenize": run_tokenize}[a.cmd](a)


if __name__ == "__main__":
    main()
