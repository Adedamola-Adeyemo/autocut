import json
import re
from pathlib import Path
from urllib.parse import quote

import requests

WIKIMEDIA_HEADERS = {"User-Agent": "AutoCutStudio/1.0 (https://github.com/autocut)"}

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
        return "technology city"
    seen = []
    for t in filtered:
        if t not in seen:
            seen.append(t)
        if len(seen) == 2:
            break
    return " ".join(seen)


def _plan_broll_with_llm(sentences: list[dict], max_clips: int, openai_api_key: str) -> list[dict] | None:
    transcript_lines = [f"[{s['start']:.1f}s - {s['end']:.1f}s] {s['text']}" for s in sentences]
    prompt = (
        f"You are a viral short-form video editor. Select up to {max_clips} moments "
        f"(2.5 to 3.5s long, skipping first 2s, >= 4s apart) where B-roll enhances the story.\n"
        f'Return STRICT JSON array: [{{"start": 4.5, "end": 7.5, "query": "two word query"}}]\n\n'
        + "\n".join(transcript_lines)
    )
    try:
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {openai_api_key}", "Content-Type": "application/json"},
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": prompt}], "temperature": 0.3},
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
            s, e, q = float(item["start"]), float(item["end"]), str(item["query"]).strip()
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
    if not words or video_duration < 6.0 or max_clips <= 0:
        return []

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

    slots = []
    last_end = 2.2
    for sent in sentences:
        if len(slots) >= max_clips:
            break
        slot_start = max(sent["start"], last_end + 3.8)
        slot_end = min(slot_start + 2.8, video_duration - 1.0)
        if slot_end - slot_start < 1.8:
            continue
        slots.append({
            "start": round(slot_start, 2),
            "end": round(slot_end, 2),
            "query": _extract_local_keywords(sent["text"]),
        })
        last_end = slot_end
    return slots


def _search_archive_video(query: str, used_ids: set) -> tuple[str, str, str, str] | None:
    """Zero-key public-domain MP4 video search on Internet Archive."""
    try:
        r = requests.get(
            "https://archive.org/advancedsearch.php",
            params={
                "q": f"({query}) AND mediatype:movies AND format:MPEG4",
                "fl[]": ["identifier", "title"],
                "rows": "6",
                "sort[]": "downloads desc",
                "output": "json",
            },
            timeout=12,
        )
        if r.status_code != 200:
            return None
        docs = r.json().get("response", {}).get("docs", [])
        for doc in docs:
            ident = doc.get("identifier")
            if not ident or f"ia_{ident}" in used_ids:
                continue
            meta = requests.get(f"https://archive.org/metadata/{ident}", timeout=12)
            if meta.status_code != 200:
                continue
            files = meta.json().get("files", [])
            mp4s = [
                f for f in files
                if str(f.get("name", "")).lower().endswith(".mp4")
                and 150_000 < int(f.get("size") or 0) < 25_000_000
            ]
            if mp4s:
                mp4s.sort(key=lambda f: int(f.get("size") or 0))
                fname = mp4s[0]["name"]
                used_ids.add(f"ia_{ident}")
                url = f"https://archive.org/download/{ident}/{quote(fname)}"
                return f"ia_{ident}", url, "video", ".mp4"
    except Exception:
        pass
    return None


def _search_wikimedia_image(query: str, used_ids: set) -> tuple[str, str, str, str] | None:
    """Zero-key high-res stock photo search on Wikimedia Commons (animated via Ken Burns)."""
    try:
        r = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            headers=WIKIMEDIA_HEADERS,
            params={
                "action": "query",
                "generator": "search",
                "gsrnamespace": "6",
                "gsrsearch": f"{query} filetype:bitmap",
                "gsrlimit": "8",
                "prop": "imageinfo",
                "iiprop": "url|mime|size",
                "iiurlwidth": "1280",
                "format": "json",
            },
            timeout=12,
        )
        if r.status_code != 200:
            return None
        pages = r.json().get("query", {}).get("pages", {})
        for page in pages.values():
            pid = f"wm_{page.get('pageid')}"
            if pid in used_ids:
                continue
            info_list = page.get("imageinfo", [])
            if not info_list:
                continue
            info = info_list[0]
            mime = info.get("mime", "")
            if mime not in ("image/jpeg", "image/png"):
                continue
            if (info.get("width") or 0) < 600:
                continue
            url = info.get("thumburl") or info.get("url")
            if url:
                used_ids.add(pid)
                ext = ".png" if mime == "image/png" else ".jpg"
                return pid, url, "image", ext
    except Exception:
        pass
    return None


def _search_pexels_video(query: str, api_key: str, vertical: bool, used_ids: set):
    resp = requests.get(
        "https://api.pexels.com/v1/videos/search",
        headers={"Authorization": api_key},
        params={"query": query, "per_page": 6, "orientation": "portrait" if vertical else "landscape"},
        timeout=15,
    )
    if resp.status_code != 200:
        return None
    for vid in resp.json().get("videos", []):
        vid_id = f"pexels_{vid.get('id')}"
        if vid_id in used_ids:
            continue
        files = [f for f in vid.get("video_files", []) if f.get("file_type") == "video/mp4"]
        if not files:
            continue
        files.sort(key=lambda f: abs((f.get("width") or 1080) - 1080))
        used_ids.add(vid_id)
        return vid_id, files[0]["link"], "video", ".mp4"
    return None


def _search_pixabay_video(query: str, api_key: str, used_ids: set):
    resp = requests.get(
        "https://pixabay.com/api/videos/",
        params={"key": api_key, "q": query, "per_page": 6},
        timeout=15,
    )
    if resp.status_code != 200:
        return None
    for hit in resp.json().get("hits", []):
        vid_id = f"pixabay_{hit.get('id')}"
        if vid_id in used_ids:
            continue
        vids = hit.get("videos", {})
        url = (vids.get("medium") or vids.get("large") or vids.get("small") or {}).get("url")
        if url:
            used_ids.add(vid_id)
            return vid_id, url, "video", ".mp4"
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
    resolved = []
    used_ids: set[str] = set()
    custom_list = custom_broll_paths or []

    for idx, slot in enumerate(slots):
        if provider == "custom":
            if idx < len(custom_list):
                resolved.append({
                    **slot,
                    "path": custom_list[idx],
                    "media_type": "video",
                    "source": f"Custom Upload ({Path(custom_list[idx]).name})",
                })
            continue

        query = slot["query"]
        result = None
        source_label = ""

        if provider == "pexels" and pexels_key:
            result = _search_pexels_video(query, pexels_key, vertical, used_ids)
            source_label = f"Pexels ({query})"
        elif provider == "pixabay" and pixabay_key:
            result = _search_pixabay_video(query, pixabay_key, used_ids)
            source_label = f"Pixabay ({query})"
        else:
            # Zero-key free mode: try Internet Archive MP4, then Wikimedia Ken Burns photo
            result = _search_archive_video(query, used_ids)
            if result:
                source_label = f"Archive.org Video ({query})"
            else:
                result = _search_wikimedia_image(query, used_ids)
                if not result and " " in query:
                    result = _search_wikimedia_image(query.split()[0], used_ids)
                source_label = f"Wikimedia Ken Burns ({query})"

        if not result:
            if idx < len(custom_list):
                resolved.append({
                    **slot,
                    "path": custom_list[idx],
                    "media_type": "video",
                    "source": f"Custom Upload ({Path(custom_list[idx]).name})",
                })
            continue

        vid_id, url, media_type, ext = result
        dl_path = work_dir / f"broll_{idx}_{vid_id}{ext}"
        try:
            headers = WIKIMEDIA_HEADERS if "wikimedia.org" in url else {}
            with requests.get(url, headers=headers, stream=True, timeout=30) as r:
                r.raise_for_status()
                with open(dl_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
            resolved.append({
                **slot,
                "path": str(dl_path),
                "media_type": media_type,
                "source": source_label,
            })
        except Exception:
            continue

    return resolved
