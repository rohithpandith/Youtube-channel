#!/usr/bin/env python3
"""Upload a video to YouTube via the YouTube Data API v3."""

import argparse
import http.client
import os
import random
import re
import sys
import time

import httplib2
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
CLIENT_SECRETS_FILE = "client_secrets.json"
TOKEN_FILE = "token.json"

CHUNK_SIZE = 8 * 1024 * 1024
MAX_RETRIES = 10
RETRIABLE_STATUS_CODES = {500, 502, 503, 504}
MAX_TAGS_CHARS = 500
MAX_DESCRIPTION_BYTES = 5000
SHORTS_HASHTAG = "#Shorts"
RETRIABLE_EXCEPTIONS = (
    httplib2.HttpLib2Error,
    IOError,
    http.client.NotConnected,
    http.client.IncompleteRead,
    http.client.ImproperConnectionState,
    http.client.CannotSendRequest,
    http.client.CannotSendHeader,
    http.client.ResponseNotReady,
    http.client.BadStatusLine,
)


def get_credentials(
    client_secrets_file: str = CLIENT_SECRETS_FILE, token_file: str = TOKEN_FILE
) -> Credentials:
    creds = None
    if os.path.exists(token_file):
        creds = Credentials.from_authorized_user_file(token_file, SCOPES)
    if creds and creds.valid:
        return creds
    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except Exception as exc:
            print(f"Token refresh failed ({exc}); re-running OAuth flow.")
            creds = None
    if not creds or not creds.valid:
        if not os.path.exists(client_secrets_file):
            sys.exit(
                f"{client_secrets_file} not found. Create OAuth 'Desktop app' credentials in "
                "Google Cloud Console and save the JSON as client_secrets.json."
            )
        flow = InstalledAppFlow.from_client_secrets_file(client_secrets_file, SCOPES)
        creds = flow.run_local_server(port=0)
    fd = os.open(token_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(creds.to_json())
    os.chmod(token_file, 0o600)
    return creds


def clean_text(text: str) -> str:
    return text.replace("<", "").replace(">", "")


def clean_tags(tags: list[str]) -> list[str]:
    cleaned, total = [], 0
    for tag in (clean_text(t).strip() for t in tags):
        cost = len(tag) + (2 if " " in tag else 0) + (1 if cleaned else 0)
        if not tag or total + cost > MAX_TAGS_CHARS:
            continue
        cleaned.append(tag)
        total += cost
    return cleaned


def add_shorts_hashtag(title: str, description: str) -> str:
    """Append #Shorts to the description unless it or the title has it, within YouTube's size limit."""
    pattern = rf"(?<!\S){SHORTS_HASHTAG}\b"
    kept = description.encode()[:MAX_DESCRIPTION_BYTES].decode(errors="ignore")
    if re.search(pattern, f"{title}\n{kept}", re.IGNORECASE):
        return kept
    suffix = f"\n\n{SHORTS_HASHTAG}"
    kept = description.encode()[: MAX_DESCRIPTION_BYTES - len(suffix)].decode(errors="ignore")
    return f"{kept}{suffix}".lstrip()


def get_youtube_service():
    return build("youtube", "v3", credentials=get_credentials())


def resumable_upload(request) -> dict:
    response = None
    retry = 0
    while response is None:
        error = None
        try:
            status, response = request.next_chunk()
            if status:
                print(f"  uploaded {int(status.progress() * 100)}%", flush=True)
        except HttpError as e:
            if e.resp.status in RETRIABLE_STATUS_CODES:
                error = f"retriable HTTP error {e.resp.status}: {e.content!r}"
            else:
                raise
        except RETRIABLE_EXCEPTIONS as e:
            error = f"retriable error: {e}"

        if error:
            retry += 1
            if retry > MAX_RETRIES:
                sys.exit(f"Upload failed after {MAX_RETRIES} retries: {error}")
            sleep_seconds = random.random() * (2**retry)
            print(f"  {error}; retrying in {sleep_seconds:.1f}s ({retry}/{MAX_RETRIES})")
            time.sleep(sleep_seconds)
        else:
            retry = 0
    return response


def upload_video(
    file: str,
    title: str,
    description: str = "",
    tags: list[str] | None = None,
    category: str = "22",
    privacy: str = "private",
    made_for_kids: bool = False,
    *,
    shorts: bool = False,
    youtube=None,
) -> str:
    """Upload `file` to YouTube and return the new video ID."""
    if not os.path.exists(file):
        sys.exit(f"Video file not found: {file}")

    if youtube is None:
        youtube = get_youtube_service()
    title = clean_text(title)[:100]
    description = clean_text(description)
    if shorts:
        description = add_shorts_hashtag(title, description)
    body = {
        "snippet": {
            "title": title,
            "description": description[:5000],
            "tags": clean_tags(tags or []),
            "categoryId": category,
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": made_for_kids,
        },
    }
    media = MediaFileUpload(file, chunksize=CHUNK_SIZE, resumable=True, mimetype="video/*")
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    print(f"Uploading {file} to YouTube ...", flush=True)
    response = resumable_upload(request)
    if "id" not in response:
        sys.exit(f"Upload failed with unexpected response: {response}")

    video_id = response["id"]
    print(f"Upload complete. Video ID: {video_id}")
    print(f"URL: https://www.youtube.com/watch?v={video_id}")
    return video_id


def parse_tags(value: str | None) -> list[str]:
    return [t.strip() for t in value.split(",") if t.strip()] if value else []


def add_upload_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--description", default="", help="Video description.")
    parser.add_argument("--tags", help="Comma-separated list of tags.")
    parser.add_argument("--category", default="22", help="YouTube category ID (default: 22, People & Blogs).")
    parser.add_argument(
        "--privacy",
        choices=["private", "unlisted", "public"],
        default="private",
        help="Privacy status (default: private).",
    )
    parser.add_argument("--made-for-kids", action="store_true", help="Mark the video as made for kids.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True, help="Path to the video file.")
    parser.add_argument("--title", required=True, help="Video title (max 100 chars).")
    add_upload_args(parser)
    args = parser.parse_args()
    upload_video(
        file=args.file,
        title=args.title,
        description=args.description,
        tags=parse_tags(args.tags),
        category=args.category,
        privacy=args.privacy,
        made_for_kids=args.made_for_kids,
    )


if __name__ == "__main__":
    main()
