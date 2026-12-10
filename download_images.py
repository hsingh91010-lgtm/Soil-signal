
import os
import time
import json
import requests

from crop_info import CROP_INFO

FOLDER = "static/images"
os.makedirs(FOLDER, exist_ok=True)

API = "https://commons.wikimedia.org/w/api.php"

headers = {
    "User-Agent": "SoilSignal/1.0 (https://github.com/hsingh91010-lgtm/Soil-signal)"
}

credits = {}

for crop, info in CROP_INFO.items():
    print(f"Searching for {crop}...")

    try:
        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": info["scientific_name"] + " filetype:bitmap",
            "gsrnamespace": 6,
            "gsrlimit": 10,
            "prop": "imageinfo",
            "iiprop": "url|extmetadata|mime",
            "iiurlwidth": 800,
            "format": "json"
        }

        response = requests.get(
            API,
            params=params,
            headers=headers,
            timeout=30
        )

        response.raise_for_status()

        pages = response.json().get(
            "query", {}
        ).get("pages", {})

        found = False

        for page in pages.values():
            image = page["imageinfo"][0]
            metadata = image.get("extmetadata", {})

            license_name = metadata.get(
                "LicenseShortName", {}
            ).get("value", "")

            if license_name not in [
                "CC0",
                "Public domain",
                "CC BY 4.0",
                "CC BY-SA 4.0",
                "CC BY 3.0",
                "CC BY-SA 3.0"
            ]:
                continue

            if image.get("mime") != "image/jpeg":
                continue

            url = image.get("thumburl", image["url"])

            photo = requests.get(
                url,
                headers=headers,
                timeout=30
            )

            photo.raise_for_status()

            if not photo.headers.get(
                "Content-Type", ""
            ).startswith("image/jpeg"):
                continue

            path = os.path.join(FOLDER, crop + ".jpg")

            with open(path, "wb") as file:
                file.write(photo.content)

            credits[crop] = {
                "source": image.get("descriptionurl", ""),
                "license": license_name,
                "license_url": metadata.get(
                    "LicenseUrl", {}
                ).get("value", ""),
                "author": metadata.get(
                    "Artist", {}
                ).get("value", ""),
                "title": page.get("title", "")
            }

            with open(
                os.path.join(FOLDER, "credits.json"),
                "w",
                encoding="utf-8"
            ) as file:
                json.dump(credits, file, indent=4)

            print(f"Downloaded: {crop}.jpg")
            found = True
            break

        if not found:
            print(f"No suitable image found for {crop}")

    except Exception as error:
        print(f"Failed for {crop}: {error}")

    time.sleep(3)

print("Image download process completed.")
print(f"Total images downloaded: {len(credits)}")
