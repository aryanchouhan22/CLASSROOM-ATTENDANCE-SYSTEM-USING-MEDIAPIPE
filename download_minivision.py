# download_minivision.py

import urllib.request
import zipfile
import io
import os

URL = "https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/archive/refs/heads/master.zip"
ZIP_NAME = "minivision.zip"
TARGET = "Silent-Face-Anti-Spoofing"

print("Downloading...")

urllib.request.urlretrieve(URL, ZIP_NAME)

print("Download complete.")

print("Extracting...")

with zipfile.ZipFile(ZIP_NAME, "r") as z:
    z.extractall(".")

# rename folder if needed
if os.path.isdir("Silent-Face-Anti-Spoofing-master"):
    if os.path.exists(TARGET):
        print("Removing old folder:", TARGET)
        import shutil
        shutil.rmtree(TARGET)
    os.rename("Silent-Face-Anti-Spoofing-master", TARGET)

# cleanup zip
if os.path.exists(ZIP_NAME):
    os.remove(ZIP_NAME)

print("Done.")
print("Check folder:", TARGET)
