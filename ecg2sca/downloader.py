import os
import sys
import logging
import urllib.request

log = logging.getLogger("ecg2sca.downloader")

def download_encoder(url: str, dest_path: str):
    """
    Downloads the VAE encoder model weights from a specified URL to a local destination path.
    Includes console feedback showing progress of the download.
    """
    dest_dir = os.path.dirname(dest_path)
    if dest_dir:
        os.makedirs(dest_dir, exist_ok=True)

    log.info(f"Downloading VAE encoder weights from: {url}")
    log.info(f"Saving to: {dest_path}")

    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        )
        with urllib.request.urlopen(req) as response, open(dest_path, "wb") as out_file:
            content_length = response.headers.get("Content-Length")
            total_size = int(content_length) if content_length is not None else 0
            
            downloaded = 0
            block_size = 1024 * 64
            
            while True:
                buffer = response.read(block_size)
                if not buffer:
                    break
                downloaded += len(buffer)
                out_file.write(buffer)
                
                if total_size > 0:
                    percent = (downloaded / total_size) * 100
                    mb_downloaded = downloaded / (1024 * 1024)
                    mb_total = total_size / (1024 * 1024)
                    sys.stdout.write(
                        f"\rDownloading encoder: {percent:.1f}% ({mb_downloaded:.1f} MB / {mb_total:.1f} MB)"
                    )
                else:
                    mb_downloaded = downloaded / (1024 * 1024)
                    sys.stdout.write(f"\rDownloading encoder: {mb_downloaded:.1f} MB (unknown size)")
                sys.stdout.flush()
                
            print("\nDownload completed successfully.")
            
    except Exception as e:
        log.error(f"Error downloading encoder weights: {e}")
        if os.path.exists(dest_path):
            try:
                os.remove(dest_path)
            except Exception:
                pass
        raise e
