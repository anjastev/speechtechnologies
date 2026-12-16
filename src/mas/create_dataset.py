
import os
import re
import json
import shutil

from pytube import YouTube
from pytube.innertube import _default_clients
from tqdm import tqdm
from moviepy.editor import VideoFileClip


# Workaround for a pytube bug
_default_clients["ANDROID"]["context"]["client"]["clientVersion"] = "19.08.35"
_default_clients["IOS"]["context"]["client"]["clientVersion"] = "19.08.35"
_default_clients["ANDROID_EMBED"]["context"]["client"]["clientVersion"] = "19.08.35"
_default_clients["IOS_EMBED"]["context"]["client"]["clientVersion"] = "19.08.35"
_default_clients["IOS_MUSIC"]["context"]["client"]["clientVersion"] = "6.41"
_default_clients["ANDROID_MUSIC"] = _default_clients["ANDROID_CREATOR"]


# Convert video titles into valid filenames
def sanitize_filename(filename):
    sanitized = filename.strip().replace(" ", "_")
    sanitized = re.sub(r'''[\/:*?"<>|,()\[\]']''', '', sanitized)
    sanitized = re.sub(r'_{2,}', '_', sanitized)
    return sanitized


# Download a YouTube video
def download(link, path):
    youtube_object = YouTube(link)

    title = sanitize_filename(youtube_object.title)

    stream = youtube_object.streams.get_highest_resolution()

    stream.download(
        output_path=path,
        filename=title + ".mp4"
    )

    return os.path.join(path, title + ".mp4")


# Create the MAS dataset
def make_dataset(path="data/raw/MAS"):

    # Create output folders
    os.makedirs(os.path.join(path, "temp"), exist_ok=True)
    os.makedirs(os.path.join(path, "clips"), exist_ok=True)

    # Check JSON files
    annotations_file = "../../jsons/annotations.json"
    videos_file = "../../jsons/videos.json"

    if not os.path.exists(annotations_file):
        raise FileNotFoundError(f"Missing file: {annotations_file}")

    if not os.path.exists(videos_file):
        raise FileNotFoundError(f"Missing file: {videos_file}")

    # Copy annotations
    shutil.copy(
        annotations_file,
        os.path.join(path, "annotations.json")
    )

    # Load video information
    with open(videos_file, "r", encoding="utf-8") as f:
        videos = json.load(f)

    # Process videos
    for video in tqdm(videos, desc="Downloading MAS videos"):

        video_path = None
        video_obj = None

        try:
            link = videos[video][0]
            clips = videos[video][1]

            # Download original video
            video_path = download(
                link,
                os.path.join(path, "temp")
            )

            # Open video
            video_obj = VideoFileClip(video_path)

            # Extract individual clips
            for start, duration, title in clips:

                output_path = os.path.join(
                    path,
                    "clips",
                    title
                )

                clip = video_obj.subclip(
                    start,
                    start + duration
                )

                clip.write_videofile(
                    output_path,
                    verbose=False,
                    logger=None
                )

                clip.close()

            video_obj.close()
            video_obj = None

            # Remove original downloaded video
            os.remove(video_path)
            video_path = None

        except Exception as e:
            print(f"\nCould not retrieve video {video}:")
            print(e)

            if video_obj is not None:
                video_obj.close()

            if video_path is not None and os.path.exists(video_path):
                os.remove(video_path)

    print("\nMAS dataset processing finished.")


if __name__ == "__main__":
    make_dataset(path="../../data/raw/MAS")
