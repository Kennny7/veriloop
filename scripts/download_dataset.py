"""Standalone script to download the real Nobel Prize + Wikipedia snapshot into data/seed/."""

from pathlib import Path

from veriloop.config import get_settings
from veriloop.ingestion.nobel_loader import download_nobel_snapshot


def main() -> None:
    settings = get_settings()
    out = Path(settings.seed_data_dir) / "nobel_snapshot.json"
    print(f"Downloading Nobel Prize data ({settings.nobel_start_year}-{settings.nobel_end_year}) to {out} ...")
    snap = download_nobel_snapshot(
        output_path=out,
        start_year=settings.nobel_start_year,
        end_year=settings.nobel_end_year,
    )
    print(
        f"Done: {len(snap['prizes'])} prizes, {len(snap['laureate_details'])} laureates, "
        f"{len(snap['wiki_summaries'])} Wikipedia summaries."
    )


if __name__ == "__main__":
    main()
