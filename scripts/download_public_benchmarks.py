"""Download the three public benchmark CSVs into data/."""

from __future__ import annotations

import csv
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

DATA = Path(__file__).resolve().parents[1] / "data"
WEATHER_URL = (
    "https://raw.githubusercontent.com/vega/vega-datasets/"
    "360675726da45d8f416ba57ffff2c0cec05c5e4b/data/weather.csv"
)
FIRES_URL = "https://archive.ics.uci.edu/static/public/162/forest+fires.zip"
PENGUINS_URL = (
    "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/"
    "8957207b78d6ccd1b4654a9dd9c9041b657478ab/inst/extdata/penguins_raw.csv"
)
WEATHER_COLUMNS = {
    name: name for name in ("location", "date", "temp_min", "temp_max", "wind", "precipitation")
}
PENGUINS_COLUMNS = {
    "Species": "species",
    "Island": "island",
    "Sex": "sex",
    "Date Egg": "date_egg",
    "Clutch Completion": "clutch_completion",
    "Culmen Length (mm)": "bill_length_mm",
    "Culmen Depth (mm)": "bill_depth_mm",
    "Flipper Length (mm)": "flipper_length_mm",
    "Delta 15 N (o/oo)": "delta_15_n",
    "Delta 13 C (o/oo)": "delta_13_c",
    "Body Mass (g)": "body_mass_g",
}


def download(url: str, checksum: str) -> bytes:
    with urlopen(url, timeout=30) as response:
        payload = response.read()
    if sha256(payload).hexdigest() != checksum:
        raise ValueError(f"Source checksum changed for {url}")
    return payload


def project(payload: bytes, columns: dict[str, str]) -> bytes:
    source = csv.DictReader(StringIO(payload.decode("utf-8"), newline=""))
    output = StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(columns.values())
    for row in source:
        writer.writerow("" if row[name] == "NA" else row[name] for name in columns)
    return output.getvalue().encode("utf-8")


def main() -> None:
    weather = download(
        WEATHER_URL, "27219f1ca8dbd94c9b6f4b9f4f52ab2f1eb33dfdcf719cd9fc6481ed50b74549"
    )
    forest_archive = download(
        FIRES_URL, "abd40d6142b5e30fea73ff7292f91dcdd8b64bf3b3f36e20f96c37f5d14f06fb"
    )
    penguins = download(
        PENGUINS_URL, "144f623143c9360fd77322a4f86acb06dc198814dbd2669724c63e6457b907bd"
    )
    with ZipFile(BytesIO(forest_archive)) as archive:
        fires = archive.read("forestfires.csv")
    datasets = {
        "vega_weather": project(weather, WEATHER_COLUMNS),
        "forest_fires": fires,
        "palmer_penguins": project(penguins, PENGUINS_COLUMNS),
    }
    DATA.mkdir(parents=True, exist_ok=True)
    for name, payload in datasets.items():
        path = DATA / f"{name}.csv"
        path.write_bytes(payload)
        print(path)


if __name__ == "__main__":
    main()
