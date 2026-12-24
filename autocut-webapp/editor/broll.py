import json
import re
from pathlib import Path

import requests

STOPWORDS = {
    "about", "above", "after", "again", "against", "almost", "alone", "along",
    "already", "also", "although", "always", "among", "another", "anyone",
    "anything", "around", "because", "become", "before", "being", "below",
    "between", "both", "cannot", "could", "doing", "during", "either", "enough",
    "every", "everyone", "everything", "first", "found", "from", "going",
    "gonna", "great", "having", "herself", "himself", "however", "inside",
    "instead", "into", "just", "know", "like", "literally", "little", "looking",
    "maybe", "might", "more", "most", "much", "myself", "need", "never",
    "nothing", "often", "only", "other", "otherwise", "outside", "over",
    "people", "perhaps", "pretty", "quite", "really", "right", "should",
    "since", "some", "someone", "something", "sometimes", "still", "such",
    "sure", "take", "tell", "than", "that", "their", "them", "then", "there",
    "these", "they", "thing", "things", "think", "this", "those", "though",
    "through", "today", "together", "told", "took", "toward", "under",
    "until", "very", "want", "wanted", "wanna", "ways", "well", "were",
    "what", "whatever", "when", "where", "which", "while", "will", "with",
    "within", "without", "would", "yeah", "your", "yourself",
}


def _extract_local_keywords(text: str) -> str:
    tokens = re.findall(r"[a-zA-Z]{4,}", text.lower())
    filtered = [t for t in tokens if t not in STOPWORDS]
    if not filtered:
        return "modern workspace technology"
    # Prefer top 2 distinct informative terms
    seen = []
    for t in filtered:
        if t not in seen:
            seen.append(t)
        if len(seen) == 2:
            break
    return " ".join(seen)


def _plan_broll_with_llm(
    sentences: list[dict],
    max_clips: int,
    openai_api_key: str,
) -> list[dict] | None:
    """Use an OpenAI-compatible LLM to pick high-impact visual B-roll moments."""
    transcript_lines = [
        f"[{s['start']:.1f}s - {s['end']:.1f}s] {s['text']}"
        for s in sentences
    ]
    prompt = (
        f"You are a viral short-form video editor. Given these timestamped transcript lines, "
        f"select up to {max_clips} moments (each 2.5 to 3.5 seconds long, skipping the first 2 seconds) "
        f"where stock B-roll footage would visually enhance the story. Leave >= 4s gaps between B-roll.\n"
        f"Return STRICT JSON array of objects: "
        f'[{{"start": 4.5, "end": 7.5, "query": "two word stock video query"}}]\n\n'
        + "\n".join(transcript_lines)
    )
    try:
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {openai_api_key}", "Content-Type": "application/json"},
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
            },
            timeout=20,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        match = re.search(r"\[.*\]", content, re.S)
        if not match:
            return None
        items = json.loads(match.group(0))
        valid = []
        for item in items:
            s = float(item["start"])
            e = float(item["end"])
            q = str(item["query"]).strip()
            if e - s >= 1.5 and q:
                valid.append({"start": s, "end": min(s + 3.5, e), "query": q})
        return valid[:max_clips]
    except Exception:
        return None


def plan_broll_slots(
    words: list[dict],
    video_duration: float,
    max_clips: int = 4,
    openai_api_key: str = "",
) -> list[dict]:
    """Group Whisper words into candidate windows and choose B-roll slots."""
    if not words or video_duration < 6.0 or max_clips <= 0:
        return []

    # Build ~5s sentence chunks
    sentences = []
    cur_words = []
    for w in words:
        cur_words.append(w)
        dur = cur_words[-1]["end"] - cur_words[0]["start"]
        if dur >= 4.5 or w["text"].endswith((".", "!", "?")):
            sentences.append({
                "start": cur_words[0]["start"],
                "end": cur_words[-1]["end"],
                "text": " ".join(x["text"] for x in cur_words),
            })
            cur_words = []
    if cur_words:
        sentences.append({
            "start": cur_words[0]["start"],
            "end": cur_words[-1]["end"],
            "text": " ".join(x["text"] for x in cur_words),
        })

    if openai_api_key:
        llm_slots = _plan_broll_with_llm(sentences, max_clips, openai_api_key)
        if llm_slots:
            return llm_slots

    # Local heuristic slot selector: skip hook (first 2.2s) and space out B-roll
    slots = []
    last_end = 2.2
    for sent in sentences:
        if len(slots) >= max_clips:
            break
        slot_start = max(sent["start"], last_end + 3.8)
        slot_end = min(slot_start + 2.8, video_duration - 1.0)
        if slot_end - slot_start < 1.8:
            continue
        query = _extract_local_keywords(sent["text"])
        slots.append({"start": round(slot_start, 2), "end": round(slot_end, 2), "query": query})
        last_end = slot_end

    return slots


def _search_pexels_video(query: str, api_key: str, vertical: bool, used_ids: set) -> tuple[str, str] | None:
    headers = {"Authorization": api_key}
    orientation = "portrait" if vertical else "landscape"
    resp = requests.get(
        "https://api.pexels.com/v1/videos/search",
        headers=headers,
        params={"query": query, "per_page": 6, "orientation": orientation},
        timeout=15,
    )
    if resp.status_code != 200:
        return None
    videos = resp.json().get("videos", [])
    for vid in videos:
        vid_id = f"pexels_{vid.get('id')}"
        if vid_id in used_ids:
            continue
        files = [f for f in vid.get("video_files", []) if f.get("file_type") == "video/mp4"]
        if not files:
            continue
        # Prefer crisp HD without massive 4K download overhead
        files.sort(key=lambda f: abs((f.get("width") or 1080) - 1080))
        used_ids.add(vid_id)
        return vid_id, files[0]["link"]
    return None


def _search_pixabay_video(query: str, api_key: str, used_ids: set) -> tuple[str, str] | None:
    resp = requests.get(
        "https://pixabay.com/api/videos/",
        params={"key": api_key, "q": query, "per_page": 6},
        timeout=15,
    )
    if resp.status_code != 200:
        return None
    hits = resp.json().get("hits", [])
    for hit in hits:
        vid_id = f"pixabay_{hit.get('id')}"
        if vid_id in used_ids:
            continue
        vids = hit.get("videos", {})
        url = (vids.get("medium") or vids.get("large") or vids.get("small") or {}).get("url")
        if url:
            used_ids.add(vid_id)
            return vid_id, url
    return None


def fetch_broll_clips(
    slots: list[dict],
    work_dir: Path,
    provider: str,
    vertical: bool,
    pexels_key: str = "",
    pixabay_key: str = "",
    custom_broll_paths: list[str] | None = None,
) -> list[dict]:
    """Resolve each planned B-roll slot to a local MP4 file."""
    resolved = []
    used_ids: set[str] = set()
    custom_list = custom_broll_paths or []

    for idx, slot in enumerate(slots):
        if provider == "custom" or (not pexels_key and not pixabay_key):
            if idx < len(custom_list):
                resolved.append({
                    **slot,
                    "path": custom_list[idx],
                    "source": f"Custom Upload ({Path(custom_list[idx]).name})",
                })
            continue

        query = slot["query"]
        result = None
        if provider == "pexels" and pexels_key:
            result = _search_pexels_video(query, pexels_key, vertical, used_ids)
            if not result and " " in query:
                result = _search_pexels_video(query.split()[0], pexels_key, vertical, used_ids)
        elif provider == "pixabay" and pixabay_key:
            result = _search_pixabay_video(query, pixabay_key, used_ids)
            if not result and " " in query:
                result = _search_pixabay_video(query.split()[0], pixabay_key, used_ids)

        if not result:
            # Fallback to custom B-roll if stock search returned empty
            if idx < len(custom_list):
                resolved.append({
                    **slot,
                    "path": custom_list[idx],
                    "source": f"Custom Upload ({Path(custom_list[idx]).name})",
                })
            continue

        vid_id, url = result
        dl_path = work_dir / f"broll_{idx}_{vid_id}.mp4"
        try:
            with requests.get(url, stream=True, timeout=30) as r:
                r.raise_for_status()
                with open(dl_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
            resolved.append({
                **slot,
                "path": str(dl_path),
                "source": f"{provider.title()} Stock ({query})",
            })
        except Exception:
            continue

    return resolved