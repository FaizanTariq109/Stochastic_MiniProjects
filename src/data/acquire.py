"""Explicit acquisition only. UI must never import this module."""
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import time
import zipfile

import requests
from src.config import ROOT

LOG = logging.getLogger(__name__)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(url: str, target: Path) -> Path:
    """Idempotent, bounded GET; never overwrite an existing immutable raw file."""
    if target.exists():
        return target
    if os.environ.get("SIL_OFFLINE")=="1":
        raise FileNotFoundError(f"Offline mode: missing {target.relative_to(ROOT)}; explicitly fetch online or supply the original file")
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=(15, 60))
            r.raise_for_status()
            target.write_bytes(r.content)
            return target
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)
    raise RuntimeError("Download failed")


def safe_extract(archive: Path, target: Path) -> None:
    root = target.resolve()
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            destination = (root / member.filename).resolve()
            if not destination.is_relative_to(root):
                raise ValueError(f"Unsafe ZIP member: {member.filename}")
            if not destination.exists():
                z.extract(member, root)


def register(module: str, path: Path, url: str, source: str, terms: str,
             source_type: str = "observed", **extra) -> None:
    registry_path = ROOT / "configs/datasets.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8-sig"))
    entries = registry["datasets"]
    relative = path.relative_to(ROOT).as_posix()
    entry = dict(module=module, source=source, source_type=source_type,
                 license_or_terms=terms, url=url,
                 downloaded_at=datetime.now(timezone.utc).isoformat(),
                 sha256=sha256(path), size_bytes=path.stat().st_size,
                 original_filename=path.name, raw_path=relative, **extra)
    if not any(e["raw_path"] == relative for e in entries):
        entries.append(entry)
    registry["status"] = "Acquisition in progress; inspect audits before modelling"
    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def fetch_f1() -> None:
    import fastf1
    cache = ROOT / "data/cache/fastf1"
    cache.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache))
    for name in ("Bahrain", "Spain", "Hungary", "Italy", "Abu Dhabi"):
        target = ROOT / f"data/raw/f1/{name.replace(' ', '_')}_2024.csv"
        if target.exists():
            continue
        session = fastf1.get_session(2024, name, "R")
        session.load(laps=True, telemetry=False, weather=True, messages=True)
        laps = session.laps.copy()
        laps["LapSeconds"] = laps.LapTime.dt.total_seconds()
        laps["Race"] = name
        target.parent.mkdir(parents=True, exist_ok=True)
        laps.to_csv(target, index=False)
        session.weather_data.to_csv(target.with_suffix(".weather.csv"), index=False)
        register("f1", target, f"https://livetiming.formula1.com/static/{session.api_path}",
                 "Formula 1 timing via FastF1 3.6.1",
                 "FastF1 code MIT; underlying Formula 1 timing subject to Formula 1 rights; local educational use only, do not redistribute raw timing.",
                 transformations="FastF1 parsed session export; timedeltas retained as text; added LapSeconds and Race",
                 raw_sample_count=len(laps))


def fetch_f1_archive() -> None:
    """Approved timing mirror, used after primary FastF1 SessionNotAvailableError."""
    from urllib.parse import quote
    base = "https://raw.githubusercontent.com/TracingInsights-Archive/2024/main/"
    for name in ("Bahrain", "Spanish", "Hungarian", "Italian", "Abu Dhabi"):
        for filename in ("session_laptimes.json", "weather.json"):
            url = base + quote(f"{name} Grand Prix/Race/{filename}")
            path = download(url, ROOT / "data/raw/f1" / f"{name}_{filename}")
            register("f1", path, url, "TracingInsights 2024 archive of FastF1 observed timing",
                     "Archive MIT; underlying Formula 1 timing rights retained; local education only",
                     fallback_reason="FastF1 3.6.1 primary and timing mirror returned SessionNotAvailableError for 2024 Bahrain; approved archive used",
                     source_schema="LapTimes.py field mapping inspected; no telemetry downloaded")


def fetch_airport() -> None:
    url = "https://data.mendeley.com/public-api/datasets/rz28jnyg9v"
    meta_path = download(url, ROOT / "data/raw/airport/mendeley_metadata.json")
    meta = json.loads(meta_path.read_text())
    f = next(f for f in meta["files"] if f["filename"].startswith("Collected real"))
    path = download(f["content_details"]["download_url"], ROOT / "data/raw/airport" / f["filename"])
    if sha256(path) != f["content_details"]["sha256_hash"]:
        raise ValueError("Mendeley SHA256 mismatch")
    register("airport", path, f["content_details"]["download_url"], meta["name"],
             "CC BY-NC 3.0; Li et al., DOI 10.17632/rz28jnyg9v.2; observed workbook only",
             fallback_reason="4TU host refused connection; matching Figshare metadata recovered but ndownloader files HTTP 504. Only observed Mendeley workbook used; simulation workbook excluded.")


def fetch_kepler() -> None:
    url = "https://archive.stsci.edu/missions/kepler/lightcurves/0106/010619192/kplr010619192-2010174085026_llc.fits"
    path = download(url, ROOT / "data/raw/kepler/kplr010619192-2010174085026_llc.fits")
    register("kepler", path, url, "NASA Kepler / MAST",
             "Public NASA mission data; acknowledge Kepler and MAST; https://archive.stsci.edu/data-use")
    query = "select pl_name,pl_orbper,pl_tranmid,pl_trandur,pl_refname from ps where pl_name='Kepler-17 b' and default_flag=1"
    url = requests.Request("GET", "https://exoplanetarchive.ipac.caltech.edu/TAP/sync", params={"query":query,"format":"json"}).prepare().url
    path = download(url, ROOT / "data/raw/kepler/ephemeris.json")
    register("kepler", path, url, "NASA Exoplanet Archive default PS solution",
             "Public NASA archive; cite the reference supplied in pl_refname")
    query = "select pl_name,pl_orbper,pl_tranmid,pl_trandur,pl_tsystemref,pl_refname from ps where pl_name='Kepler-17 b' and default_flag=1"
    url = requests.Request("GET", "https://exoplanetarchive.ipac.caltech.edu/TAP/sync", params={"query":query,"format":"json"}).prepare().url
    path = download(url, ROOT / "data/raw/kepler/time_reference.json")
    register("kepler", path, url, "NASA Exoplanet Archive time-standard confirmation",
             "Public NASA archive; cite Desert et al. 2011")


def fetch_smog() -> None:
    # Called only after recording the measured-source access failures.
    url = "https://zenodo.org/api/records/18673725"
    meta_path = download(url, ROOT / "data/raw/smog/zenodo_metadata.json")
    meta = json.loads(meta_path.read_text())
    f = meta["files"][0]
    path = download(f["links"]["self"], ROOT / "data/raw/smog" / f["key"])
    if hashlib.md5(path.read_bytes()).hexdigest() != f["checksum"].split(":")[1]:
        raise ValueError("Zenodo archive checksum mismatch")
    safe_extract(path, path.parent / "unpacked")
    register("smog", path, f["links"]["self"], meta["metadata"]["title"],
             "CC0 (Zenodo record); underlying CAMS/Open-Meteo attribution retained", "modelled",
             fallback_reason="OpenAQ v3 HTTP 401 key required; EPA historical individual station download unavailable; measured backup inaccessible. CAMS values are not ground observations.")
