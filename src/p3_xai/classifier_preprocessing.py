"""P2 preprocessing for the legacy crop classifier's Grad-CAM workflows."""
import json
from pathlib import Path

from p3_det.data.config import REPO


def classifier_preprocessing(decisions_dir: Path | None = None) -> tuple[float, bool]:
    directory = decisions_dir or REPO / "decisions"

    def value(filename, key, provisional):
        path = directory / filename
        if path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("locked") is True:
                return record["value"][key]
        return provisional

    return (float(value("p2_crop_margin.json", "margin", 0.10)),
            bool(value("p2_clahe.json", "clahe", False)))
