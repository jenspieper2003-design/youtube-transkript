import re
import sys
from youtube_transcript_api import YouTubeTranscriptApi, NoTranscriptFound, TranscriptsDisabled


def get_video_id(url: str) -> str | None:
    patterns = [
        r"(?:v=|youtu\.be/|/embed/|/shorts/)([A-Za-z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def get_transcript(url: str) -> str:
    video_id = get_video_id(url)
    if not video_id:
        return "Fehler: Konnte keine Video-ID aus dem Link extrahieren."

    try:
        transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)

        # Bevorzuge manuell erstellte Transkripte, dann automatisch generierte
        try:
            transcript = transcript_list.find_manually_created_transcript(
                ["de", "en", "en-US", "en-GB"]
            )
        except NoTranscriptFound:
            try:
                transcript = transcript_list.find_generated_transcript(
                    ["de", "en", "en-US", "en-GB"]
                )
            except NoTranscriptFound:
                # Nimm irgendein verfügbares Transkript
                transcript = next(iter(transcript_list))

        entries = transcript.fetch()
        lines = [entry.text for entry in entries]
        return " ".join(lines)

    except TranscriptsDisabled:
        return "Fehler: Transkripte sind für dieses Video deaktiviert."
    except Exception as e:
        return f"Fehler: {e}"


def main():
    if len(sys.argv) > 1:
        url = sys.argv[1]
    else:
        url = input("YouTube-Link eingeben: ").strip()

    print("\nLade Transkript...\n")
    text = get_transcript(url)
    print(text)

    # Optional: In Datei speichern
    save = input("\n\nTranskript in Datei speichern? (j/n): ").strip().lower()
    if save == "j":
        video_id = get_video_id(url) or "transkript"
        filename = f"transkript_{video_id}.txt"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Gespeichert als: {filename}")


if __name__ == "__main__":
    main()
