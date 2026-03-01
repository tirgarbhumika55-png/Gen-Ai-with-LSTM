import requests
import os

def download_shakespeare():
    url = "https://www.gutenberg.org/ebooks/100.txt.utf-8"
    print(f"Downloading Shakespeare's Complete Works from {url}...")
    response = requests.get(url)
    if response.status_code == 200:
        with open("shakespeare.txt", "w", encoding="utf-8") as f:
            f.write(response.text)
        print("Download complete. Saved as shakespeare.txt")
    else:
        print(f"Failed to download. Status code: {response.status_code}")

if __name__ == "__main__":
    download_shakespeare()
