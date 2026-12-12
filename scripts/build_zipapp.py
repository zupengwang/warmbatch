"""Reproducible, pure-Python zipapp. Run without installing or fetching anything."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "warmbatch"


def main():
    output = ROOT / "dist" / "warmbatch.pyz"
    output.parent.mkdir(exist_ok=True)
    entries = {
        "__main__.py": b"from warmbatch.cli import main\nraise SystemExit(main())\n",
        "LICENSE": (ROOT / "LICENSE").read_bytes(),
        "warmbatch/": b"",
    }
    for p in sorted(SOURCE.iterdir()):
        if p.is_file() and p.suffix in {".py", ".js", ".css", ".html", ".typed"}:
            entries["warmbatch/" + p.name] = p.read_bytes()
    with ZipFile(output, "w") as archive:
        for name, payload in entries.items():
            info = ZipInfo(name, (2020, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (0o40755 if name.endswith("/") else 0o100644) << 16
            archive.writestr(info, payload, compress_type=ZIP_DEFLATED, compresslevel=9)
    print(output)


if __name__ == "__main__":
    main()
