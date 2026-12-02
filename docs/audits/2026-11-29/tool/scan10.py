#!/usr/bin/env python3
"""Ten-census scanner (Nov 29 2026 idea pack, section 12). Inventory pass: lists every tracked file and emits
candidate sites per census. Review verdicts come from verdicts.py and are applied by ledger.py.

Usage: scan10.py <repo_dir> <repo_name> <out_json>
"""
from __future__ import annotations
import hashlib, json, re, subprocess, sys
from pathlib import Path

CODE_EXT = {".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx"}
HTML_EXT = {".html", ".htm"}
SHELL_EXT = {".sh", ".command", ".bash", ".zsh", ".ps1", ".bat", ".cmd"}
BINARY_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".icns", ".mp4", ".webm", ".mov", ".mkv",
              ".avi", ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".pdf", ".zip", ".gz", ".tgz", ".7z", ".xls",
              ".xlsx", ".docx", ".pptx", ".woff", ".woff2", ".ttf", ".otf", ".eot", ".glb", ".gltf", ".fbx", ".obj",
              ".safetensors", ".ckpt", ".pt", ".bin", ".onnx", ".sqlite", ".db", ".pyc", ".exe", ".dll", ".so",
              ".dylib", ".jar", ".blend", ".psd", ".tif", ".tiff", ".heic", ".avif", ".pkl", ".npy", ".npz", ".parquet",
              ".sqlite3", ".svgz"}
CENSUSES = ["12.1", "12.2", "12.3", "12.4", "12.5", "12.6", "12.7", "12.8", "12.9", "12.10"]
NAMES = {"12.1": "Single-Generation Rotation", "12.2": "Unkeyed Hash", "12.3": "Embedded Contact String",
         "12.4": "Signal Handler", "12.5": "Lock Recovery", "12.6": "Outbound Field", "12.7": "Startup-Only Watcher",
         "12.8": "Seed and Draw", "12.9": "Size-as-Sameness", "12.10": "Clear-All Action"}
SHELL_CENSUSES = set(CENSUSES)


def is_test_path(rel: str) -> bool:
    p = "/" + rel.lower()
    n = Path(p).name
    return ("/tests/" in p or "/test/" in p or "/__tests__/" in p or ".test." in n or ".spec." in n
            or n.startswith("test_") or n.endswith("_test.py") or n == "conftest.py")


def is_vendor(rel: str, size: int) -> bool:
    p = rel.lower()
    return ("/vendor/" in "/" + p or "third_party/" in p or p.endswith(".min.js") or p.endswith(".min.css")
            or p.endswith("three-scene.bundle.js") or "node_modules/" in p)


def file_class(rel: str, data: bytes) -> tuple[str, str | None]:
    """Returns (class, NOT_APPLICABLE reason or None for scanned files)."""
    ext = Path(rel).suffix.lower()
    if ext in BINARY_EXT or b"\0" in data[:8192]:
        return "binary", "binary media/archive; holds no executable code paths"
    if is_vendor(rel, len(data)):
        return "vendor", "third-party or generated bundle (minified/vendored); not authored in this repo"
    if "/dist/" in "/" + rel and ext in CODE_EXT | HTML_EXT | {".css"}:
        return "generated", "build output regenerated from app/frontend/src; the source files are censused instead"
    if ext in CODE_EXT:
        if is_test_path(rel):
            return "test", "test code; runs only under the test runner, not on any shipped runtime path"
        return "code", None
    if ext in HTML_EXT:
        if b"<script" in data and not re.search(rb"<script[^>]*\ssrc=", data.split(b"</script>")[0] if False else b""):
            return "html-script", None
        return "markup", "HTML markup with no inline script"
    if ext in SHELL_EXT:
        return "shell", None
    return "data/doc", "non-executable data, documentation or config"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def strip_line_comment(ln: str, lang: str) -> bool:
    s = ln.lstrip()
    return s.startswith("#") if lang == "py" else (s.startswith("//") or s.startswith("*") or s.startswith("/*"))


def block_after(lines: list[str], i: int, lang: str, max_lines=25) -> str:
    """Body of a catch/except starting at line i (0-based)."""
    if lang == "py":
        head = lines[i]
        ind = len(head) - len(head.lstrip())
        out = [head]
        for j in range(i + 1, min(len(lines), i + max_lines)):
            l = lines[j]
            if l.strip() and (len(l) - len(l.lstrip())) <= ind:
                break
            out.append(l)
        return "\n".join(out)
    text = "\n".join(lines[i:i + max_lines])
    k = text.find("{", text.find("catch"))
    if k == -1:
        return lines[i]
    depth = 0
    for idx in range(k, len(text)):
        c = text[idx]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[:idx + 1]
    return text


def enclosing_fn(lines: list[str], i: int, lang: str) -> str:
    rx = re.compile(r"^\s*(?:async\s+)?def\s+(\w+)") if lang == "py" else re.compile(
        r"(?:function\s*\*?\s*([A-Za-z_$][\w$]*)|(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:\(|function|[A-Za-z_$][\w$]*\s*=>)|^\s*(?:async\s+)?([A-Za-z_$][\w$]*)\s*\([^)]*\)\s*\{)")
    for j in range(i, max(-1, i - 400), -1):
        m = rx.search(lines[j])
        if m:
            name = next((g for g in m.groups() if g), None)
            if name and name not in ("if", "for", "while", "switch", "catch", "return"):
                return name
    return "<module>"


def snippet(ln, m):
    if len(ln) <= 220:
        return ln.strip()[:200]
    return ln[max(0, m.start() - 100): m.end() + 100].strip()


def fn_window(lines: list[str], i: int, lang: str, back=40, fwd=40) -> str:
    return "\n".join(lines[max(0, i - back): i + fwd])


# ---------------------------------------------------------------- detectors (Nov 29 2026 idea pack, section 12)
def _grep(lines, lang, rx, skip=None, notes=None):
    for i, ln in enumerate(lines):
        if not ln.strip() or strip_line_comment(ln, lang) or (lang == "sh" and ln.lstrip().startswith(("REM ", "rem ", "::"))):
            continue
        m = rx.search(ln)
        if not m or (skip and skip.search(ln)):
            continue
        note = notes(lines, i, m) if notes else ""
        yield {"line": i + 1, "code": snippet(ln, m), "pattern": m.group(0)[:60], "auto": "review", "note": note,
               "fn": enclosing_fn(lines, i, lang)}


def _win(lines, i, back=15, fwd=15):
    return "\n".join(lines[max(0, i - back): i + fwd])


RX_ROT = re.compile(r"""['"`]\.(1|old|prev|previous|bak)['"`]|\}\.(1|old|prev|previous)['"`]|\.(log|jsonl|txt|json)\.(1|old|prev|previous)\b|\+\s*['"]\.(1|old|prev|previous)['"]|with_suffix\([^)]*\.(1|old|prev|previous)|RotatingFileHandler|TimedRotatingFileHandler|backupCount|maxBytes|max_bytes|MAX_LOG\w*|\brotate\w*\s*\(|rotate_?log|log_?rotat\w*|\bmv\b[^\n]*\.(1|old|previous)\b|Move-Item[^\n]*\.(1|old|previous)\b|FileHandler\(|appendFileSync\(|\bopen\([^)]*['"]a\+?['"]|\.open\(\s*['"]a\+?['"]|\bexec\s*>>|>>\s*"?\$\{?\w*LOG""", re.I)


def d_rotation(rel, lines, lang):
    def n(lines, i, m):
        w = _win(lines, i)
        tags = []
        if re.search(r"\.log\b|jsonl|ledger|journal|history|audit", w, re.I):
            tags.append("log-like file nearby")
        if re.search(r"rename|replace|renameSync|Move-Item|\bmv\b", w):
            tags.append("rename")
        if re.search(r"backupCount\s*=\s*([2-9]|\d\d)", w):
            tags.append("multi-generation")
        return "; ".join(tags)
    yield from _grep(lines, lang, RX_ROT, notes=n)


RX_HASH = re.compile(r"createHash\(|hashlib\.(sha\w*|md5|blake2\w*|new|file_digest)\b|subtle\.digest|createHmac\(|\bhmac\.(new|digest|compare_digest|HMAC)|\bsha256sum\b|\bshasum\b|Get-FileHash|certutil[^\n]*-hashfile")


def d_hash(rel, lines, lang):
    def n(lines, i, m):
        w = _win(lines, i, 12, 6)
        if re.search(r"hmac", lines[i], re.I):
            return "keyed (HMAC)"
        if re.search(r"readFile|read_bytes|\.read\(|createReadStream|chunk|iter_content|buffer|Buffer|bytes|content|file|stream|blob|arrayBuffer|png|image|media", w, re.I):
            return "content digest nearby"
        return ""
    yield from _grep(lines, lang, RX_HASH, notes=n)


RX_CONTACT = re.compile(r"User-Agent|user[-_]agent|USER_AGENT|\b[A-Z0-9_]*_UA\b|mailto:|[\w.+-]+@[\w-]+\.(com|org|net|io|edu|gov|us|dev|app)\b|https?://(www\.)?github\.com/[\w-]+|\bcurl\b[^\n]*\s-A\s|['\"]From['\"]\s*:", re.I)


def d_contact(rel, lines, lang):
    def n(lines, i, m):
        w = _win(lines, i, 10, 10)
        return "outbound request nearby" if re.search(r"fetch\(|requests\.|httpx|urlopen|Request\(|headers|axios|net\.request|https?\.get|curl", w) else ""
    yield from _grep(lines, lang, RX_CONTACT, notes=n)


RX_SIG = re.compile(r"""\bSIG(INT|TERM|HUP|BREAK|QUIT|USR[12])\b|process\.on\(\s*['"](exit|beforeExit|uncaughtException|unhandledRejection)|process\.once\(\s*['"](exit|beforeExit)|\batexit\.|signal\.signal\(|^\s*trap\s|add_signal_handler|except\s+KeyboardInterrupt|except\s*\([^)]*KeyboardInterrupt|app\.on\(\s*['"](before-quit|will-quit)|on_event\(\s*['"]shutdown|Register-EngineEvent|Console\]::CancelKeyPress""")


def d_signal(rel, lines, lang):
    def n(lines, i, m):
        w = "\n".join(lines[i:i + 15])
        if re.search(r"process\.exit\(\s*0?\s*\)|sys\.exit\(\s*0?\s*\)|\bexit\s+0\b|os\._exit\(\s*0\s*\)|raise SystemExit\(\s*0?\s*\)|return 0\b", w):
            return "exit 0 nearby"
        if re.search(r"process\.exit\(\s*(1|2|130|143|128|code)|sys\.exit\((1|2|130|143)|exit\s+(1|130|143)|exitCode", w):
            return "non-zero exit nearby"
        return ""
    yield from _grep(lines, lang, RX_SIG, notes=n)


RX_LOCK = re.compile(r"""\.lock['"`)]|[Ll]ock(_?[Ff]ile|_?[Pp]ath|_?[Dd]ir(ectory)?)\b|\bLOCK(_FILE|_DIR|_PATH)?\b|O_EXCL|['"]wx\+?['"]|fcntl\.(flock|lockf)|msvcrt\.locking|portalocker|\bFileLock\b|\bfilelock\b|requestSingleInstanceLock|proper-lockfile|\bmkdir\b[^\n]*[Ll]ock|threading\.R?Lock\(|asyncio\.Lock\(|multiprocessing\.Lock|navigator\.locks|BEGIN\s+(IMMEDIATE|EXCLUSIVE)|\bfunction\s+(un)?lock\s*\(|\bdef\s+_?(un)?lock\w*\(""")


def d_lock(rel, lines, lang):
    def n(lines, i, m):
        w = _win(lines, i, 10, 20)
        t = []
        if re.search(r"threading\.|asyncio\.Lock|multiprocessing\.Lock", lines[i]):
            t.append("in-process lock")
        if re.search(r"stale|mtime|age|pid|kill\(|process\.kill|os\.kill|ESRCH", w, re.I):
            t.append("stale/pid logic nearby")
        return "; ".join(t)
    yield from _grep(lines, lang, RX_LOCK, notes=n)


RX_OUT = re.compile(r"""BEGIN:VCALENDAR|BEGIN:VEVENT|text/calendar|\.ics['"`]|csv\.(writer|DictWriter)\(|\.to_csv\(|text/csv|application/pdf|printToPDF|reportlab|PDFDocument|jsPDF|pdfkit|PDFKit|new\s+Document\(|Packer\.to|openpyxl|xlsxwriter|Content-Disposition|attachment;\s*filename|\.download\s*=|\bdownload=|(?<!@)(?<![\w.])requests\.(post|put|patch)\(|httpx\.(post|put|patch)\(|(client|http|session)\.(post|put|patch)\(|FileResponse\(|StreamingResponse\(|method:\s*['"](POST|PUT|PATCH)['"]|method=['"](POST|PUT|PATCH)['"]|urlopen\(|navigator\.sendBeacon|\bcurl\b[^\n]*\s(-d|--data|-F|-X\s*POST)\b|Invoke-RestMethod|Invoke-WebRequest""")


def d_outbound(rel, lines, lang):
    def n(lines, i, m):
        w = _win(lines, i, 15, 15)
        if re.search(r"localhost|127\.0\.0\.1|0\.0\.0\.0|\bAPI_BASE|apiBase|/api/", w):
            return "local endpoint nearby"
        if re.search(r"https?://(?!localhost|127)", w):
            return "external URL nearby"
        return ""
    yield from _grep(lines, lang, RX_OUT, skip=re.compile(r"^\s*@\w+\.(post|put|patch)\("), notes=n)


RX_WATCH = re.compile(r"fs\.watch\(|fs\.watchFile\(|\bwatchFile\(|(?<![\w.])watch\(|chokidar|\bwatchdog\b|\bObserver\(\)|\.schedule\([^)]*recursive|FSEvents|\bfswatch\b|inotify|FileSystemWatcher|ReadDirectoryChanges|\bwatchfiles\b|--reload\b|\bstart_\w*watch\w*\(|\bdef\s+\w*watch\w*\(|\bfunction\s+\w*[wW]atch\w*\(|\bexport\s+function\s+\w*[wW]atch\w*\(")


def d_watch(rel, lines, lang):
    def n(lines, i, m):
        w = _win(lines, i, 10, 25)
        t = []
        if re.search(r"recursive", w):
            t.append("recursive")
        if re.search(r"\.close\(\)|unwatch|re-?watch|rewatch|stop\(\)", w):
            t.append("re-attach/close nearby")
        return "; ".join(t)
    yield from _grep(lines, lang, RX_WATCH, notes=n)


RX_SEED = re.compile(r"""\b(random_)?seeds?\b\s*[:=](?!=)|\bseed\s*\(|random\.seed|np\.random\.(seed|rand\w*|choice|normal|uniform|default_rng)|manual_seed|default_rng\(|RandomState\(|Math\.random\(|(?<![\w.])random\.(random|randint|randrange|choice|choices|sample|shuffle|uniform|gauss|Random)\(|\brng\.\w+\(|crypto\.randomInt|\bn_?(draws|samples|sims|simulations|boot|bootstrap|resamples|trials|paths)\b\s*[:=](?!=)|\b(DRAWS|N_DRAWS|SAMPLES|N_SAMPLES|SIMS|N_SIMS|N_BOOT|BOOTSTRAP\w*|N_PATHS|TRIALS)\b\s*=|\bbootstrap\w*\(|\brandom_state\s*=|\b[A-Z_]*_SEED\b|(?<![\w.])random\(\)|^\s*seed,\s*$""")


def d_seed(rel, lines, lang):
    def n(lines, i, m):
        w = _win(lines, i, 20, 30)
        t = []
        if re.search(r"Math\.random|random\.(random|choice|shuffle|randint)", lines[i]):
            t.append("unseeded draw")
        if re.search(r"""['"]seed['"]\s*:|\bseed\s*:|meta|provenance|manifest|json\.dump|toJSON|record""", w):
            t.append("recorded-in-output hint")
        return "; ".join(t)
    yield from _grep(lines, lang, RX_SEED, notes=n)


RX_SIZE = re.compile(r"""\b(mtime|mtimeMs|mtime_ns|st_mtime|st_mtime_ns|getmtime|lastModified|last_modified|ctimeMs)\b|filecmp\.cmp|shallow\s*=|\b(st_size|getsize|\.size|byteLength|\.length|bytes)\b\s*(===?|!==?)\s*[\w.\[\]'"]+\.(size|st_size|byteLength|bytes|length)\b|\b(st_size|getsize\([^)]*\)|\.size|size)\s*(===?|!==?)\s*(expected|prev|old|last|cached|known|existing|current|stored|manifest|record|entry|meta)\w*|(expected|prev|old|last|cached|known|existing|stored)\w*(Size|_size|\.size)\s*(===?|!==?)|\bETag\b|If-Modified-Since|If-None-Match""", re.I)


def d_size(rel, lines, lang):
    def n(lines, i, m):
        w = _win(lines, i, 10, 10)
        t = []
        if re.search(r"sha256|sha1|md5|hash|digest|createHash|hashlib", w, re.I):
            t.append("hash nearby")
        if re.search(r"skip|unchanged|same|changed|already|up.?to.?date|fresh|stale|cache", w, re.I):
            t.append("skip/cache logic nearby")
        return "; ".join(t)
    yield from _grep(lines, lang, RX_SIZE, notes=n)


RX_CLEAR = re.compile(r"""clear_?all|clearAll|delete_?all|deleteAll|ack(nowledge)?_?all|ackAll|acknowledgeAll|reset_?all|resetAll|dismiss_?all|dismissAll|mark_?all|markAll|remove_?all|removeAll|\bpurge\w*|\bwipe\w*|rmtree|rmSync\(|\brm\s+-[rRf]{1,3}\b|Remove-Item[^\n]*-Recurse|\brmdir\b[^\n]*/s|\bDELETE\s+FROM\b|\bTRUNCATE\b|localStorage\.clear\(|sessionStorage\.clear\(|\.deleteMany\(|bulk_?(delete|ack|clear)|Clear\s+(all|history|log|everything)|Reset\s+(all|everything|to\s+defaults)|\bemptyDir\b|fs\.rm\(|\.clear\(\)|\)\.delete\(""", re.I)


def d_clear(rel, lines, lang):
    def n(lines, i, m):
        w = _win(lines, i, 15, 20)
        t = []
        if re.search(r"\.clear\(\)", lines[i]) and not re.search(r"localStorage|sessionStorage", lines[i]):
            t.append("collection .clear()")
        if re.search(r"confirm\(|reason|undo|trash|backup|snapshot|archive|log\.|logger|audit|console\.(log|warn)", w, re.I):
            t.append("confirm/log/undo hint")
        return "; ".join(t)
    yield from _grep(lines, lang, RX_CLEAR, notes=n)


DETECTORS = {"12.1": d_rotation, "12.2": d_hash, "12.3": d_contact, "12.4": d_signal, "12.5": d_lock,
             "12.6": d_outbound, "12.7": d_watch, "12.8": d_seed, "12.9": d_size, "12.10": d_clear}


def html_script_lines(text: str) -> list[str]:
    """Keep only inline <script> bodies; other lines become blank so line numbers stay true."""
    out, inside = [], False
    for ln in text.splitlines():
        low = ln.lower()
        if "<script" in low and "src=" not in low:
            inside = True
            out.append("")
            if "</script>" in low:
                inside = False
            continue
        if "</script>" in low:
            inside = False
            out.append("")
            continue
        out.append(ln if inside else "")
    return out


def main():
    repo, name, outp = Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3])
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    files = [f for f in subprocess.run(["git", "ls-files", "-z"], cwd=repo, capture_output=True, check=True).stdout.decode().split("\0") if f]
    files.sort()
    inventory, sites = [], []
    for idx, rel in enumerate(files, 1):
        p = repo / rel
        data = p.read_bytes() if p.is_file() and not p.is_symlink() else b""
        cls, na = file_class(rel, data)
        art = {"artifact_id": f"{name[:3].upper()}-A{idx:04d}", "path": rel, "bytes": len(data), "sha256": sha(data), "class": cls,
               "censuses": {}}
        if cls in ("code", "html-script", "shell"):
            text = data.decode("utf-8", "replace")
            ext = Path(rel).suffix.lower()
            lang = "py" if ext == ".py" else ("sh" if cls == "shell" else "js")
            lines = html_script_lines(text) if cls == "html-script" else text.splitlines()
            for c in CENSUSES:
                if lang == "sh" and c not in SHELL_CENSUSES:
                    art["censuses"][c] = {"status": "NOT_APPLICABLE", "reason": "shell/batch launcher: this census targets JS/Python constructs only"}
                    continue
                found = list(DETECTORS[c](rel, lines, lang))
                ids = []
                for k, s in enumerate(found):
                    raw = lines_for = None
                    line_no = None
                    # locate line number by searching code text from the detector order
                    sid_key = f"{c}|{rel}|{s['line']}|{s.get('pattern', '')}|{k}"
                    s.update({"census": c, "file": rel, "lang": lang, "artifact_id": art["artifact_id"],
                              "site_key": hashlib.sha1(sid_key.encode()).hexdigest()[:12]})
                    sites.append(s)
                    ids.append(s["site_key"])
                art["censuses"][c] = {"status": "scanned", "sites": ids}
        else:
            for c in CENSUSES:
                art["censuses"][c] = {"status": "NOT_APPLICABLE", "reason": na}
        inventory.append(art)
    outp.write_text(json.dumps({"repo": name, "revision": rev, "inventory": inventory, "sites": sites}, indent=1))
    from collections import Counter
    print(name, rev[:7], "files", len(inventory), "sites", len(sites), dict(Counter(s["census"] for s in sites)))


if __name__ == "__main__":
    main()
