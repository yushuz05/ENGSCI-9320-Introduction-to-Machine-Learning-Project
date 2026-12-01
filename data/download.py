from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
from io import BytesIO

def prepare_data(data_folder):
    folder = Path(data_folder)
    folder.mkdir(parents=True, exist_ok=True)
    root = folder / "UCI HAR Dataset"
    if (root / "train/X_train.txt").exists() and (root / "train/Inertial Signals/body_gyro_z_train.txt").exists():
        return root
    archive = folder / "UCI HAR Dataset.zip"
    if not archive.exists():
        uploaded = Path("/content/UCI HAR Dataset.zip")
        if uploaded.exists():
            archive = uploaded
        else:
            url = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
            partial = archive.with_suffix(".part")
            urlretrieve(url, partial)
            partial.replace(archive)
    with ZipFile(archive) as outer:
        if "UCI HAR Dataset.zip" in outer.namelist():
            with ZipFile(BytesIO(outer.read("UCI HAR Dataset.zip"))) as inner:
                inner.extractall(folder)
        else:
            outer.extractall(folder)
    return root

if __name__ == "__main__":
    print(prepare_data(Path(__file__).resolve().parent))
