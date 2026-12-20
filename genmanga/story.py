# genmanga/story.py
import json
import os
import re
import time

from .config import GenConfig
from .generate import LAYOUTS, page_size, run_cases

POSE_KEYWORDS = {
    "jump_spike": ["smash", "spike", "jump", "leap", "melompat", "lompat", "loncat", "meloncat"],
    "land_squat": ["land", "landing", "mendarat", "turun"],
    "serve_toss": ["serve", "toss", "servis", "melempar bola ke atas"],
    "bump_receive": ["receive", "bump", "forearm pass", "menerima", "terima", "passing"],
    "reach": ["reach", "stretch", "dive", "diving", "menjangkau", "meraih", "meregang", "menyelam"],
    "celebrate": ["celebrate", "cheer", "victory", "win", "goal", "raise both", "merayakan", "bersorak", "menang", "gol",
                  "mengangkat kedua tangan"],
    "block_jump": ["block", "blok", "bendung"],
    "run": ["run", "sprint", "dash", "chase", "berlari", "lari", "mengejar", "dribble", "menggiring"],
    "walk": ["walk", "stroll", "berjalan", "jalan"],
    "point": ["point", "pointing", "menunjuk", "tunjuk"],
    "kick": ["kick", "shoot", "menendang", "tendang"],
    "crouch_ready": ["crouch", "squat", "ready position", "jongkok", "berjongkok", "kuda-kuda"],
    "lunge": ["lunge", "step forward", "melangkah", "menerjang"],
    "tired": ["tired", "exhausted", "out of breath", "hands on knees", "lelah", "capek", "terengah"],
    "throw": ["throw", "toss to", "pass to", "melempar", "lempar", "mengoper"],
    "face": ["face", "close-up", "close up", "closeup", "expression", "eyes", "wajah", "muka", "ekspresi", "mata",
             "tersenyum", "menangis", "berteriak"],
    "stand_ready": ["stand", "ready", "berdiri", "siap"],
}
POSE_PRIORITY = ["face", "jump_spike", "block_jump", "serve_toss", "kick", "throw", "reach", "bump_receive", "land_squat",
                 "celebrate", "lunge", "tired", "crouch_ready", "run", "point", "walk", "stand_ready"]


class Translator:
    def __init__(self, model="Helsinki-NLP/opus-mt-mul-en", device=None):
        import torch
        from transformers import MarianMTModel, MarianTokenizer
        self.torch = torch
        self.device = device or "cpu"
        self.tok = MarianTokenizer.from_pretrained(model)
        self.model = MarianMTModel.from_pretrained(model).to(self.device).eval()

    def __call__(self, texts):
        if not texts:
            return []
        with self.torch.no_grad():
            x = self.tok(texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
            y = self.model.generate(**x, max_new_tokens=96)
        return [self.tok.decode(t, skip_special_tokens=True) for t in y]


def looks_english(text):
    words = re.findall(r"[a-zA-Z']+", text.lower())
    if not words or len(words) < len(text.split()) * 0.6:
        return False
    common = {"the", "a", "an", "is", "his", "her", "with", "and", "to", "on", "in", "at", "of", "boy", "girl", "he",
              "she", "while", "into", "from", "up", "over"}
    return sum(w in common for w in words) >= max(1, len(words) // 8)


def parse_script(text, max_panels=4):
    text = text.strip()
    pages, title = [], None
    if re.search(r"(?im)^\s*panel\s*[:\-]", text):
        cur = []
        for line in text.splitlines():
            s = line.strip()
            if not s:
                continue
            m = re.match(r"(?i)^(judul|title)\s*[:\-]\s*(.+)$", s)
            if m:
                title = m.group(2).strip()
                continue
            if re.match(r"(?i)^(-{3,}|(halaman|page)\b)", s):
                if cur:
                    pages.append(cur)
                cur = []
                continue
            m = re.match(r"(?i)^panel\s*[:\-]\s*(.+)$", s)
            if m:
                body = m.group(1)
                parts = re.split(r"\|\s*(?:dialog|dialogue)\s*[:\-]\s*", body, flags=re.I)
                cur.append(dict(description=parts[0].strip(), dialogue=parts[1].strip() if len(parts) > 1 else ""))
        if cur:
            pages.append(cur)
    else:
        sents = [s.strip() for s in re.split(r"(?<=[.!?。！？])\s+|(?<=[.!?。！？][\"”」』])\s+", text) if s and s.strip()]
        panels = []
        for s in sents:
            q = re.findall(r"[\"“「『](.+?)[\"”」』]", s)
            desc = re.sub(r"[\"“「『].+?[\"”」』]", "", s).strip(" ,.;:")
            if not desc and panels:
                panels[-1]["dialogue"] = (panels[-1]["dialogue"] + " " + " ".join(q)).strip()
                continue
            panels.append(dict(description=desc or s, dialogue=" ".join(q)))
        pages = [panels[i:i + max_panels] for i in range(0, len(panels), max_panels)]
    pages = [[p for p in pg if p["description"]][:6] for pg in pages]
    return dict(title=title, pages=[pg for pg in pages if pg])


def choose_pose(text_en, text_src=""):
    found = {}
    for t in (text_en.lower(), text_src.lower()):
        for pose, kws in POSE_KEYWORDS.items():
            for kw in kws:
                m = re.search(r"(?<![a-z])" + re.escape(kw) + r"(?:s|es|ed|d|ing)?(?![a-z])", t)
                if m:
                    found[pose] = min(found.get(pose, 1e9), m.start() / max(1, len(t)))
    if not found:
        return "stand_ready", []
    if "face" in found:
        return "face", sorted(found)
    best = min(found, key=lambda p: (round(found[p], 3), POSE_PRIORITY.index(p) if p in POSE_PRIORITY else 99))
    return best, sorted(found)


def pick_reference(library_dir, pose, aspect):
    index = json.load(open(os.path.join(library_dir, "index.json"), encoding="utf-8"))
    cands = [e for e in index if e["pose"] == pose and (e.get("detected", True) or pose == "face")]
    if not cands:
        cands = [e for e in index if e["pose"] == "stand_ready"]
    best = min(cands, key=lambda e: abs(e["aspect"] - aspect) / e["aspect"])
    return os.path.join(library_dir, best["file"])


def script_to_cases(script, library_dir, cases_json, cfg: GenConfig, translator=None, story_id="story"):
    parsed = parse_script(script)
    pw, ph = page_size(cfg)
    all_desc = [p["description"] for pg in parsed["pages"] for p in pg]
    need = [d for d in all_desc if not looks_english(d)]
    tr_map = {}
    if need and translator is not None:
        try:
            tr_map = dict(zip(need, translator(need)))
        except Exception as e:
            print("Terjemahan gagal, memakai teks asli:", type(e).__name__, str(e)[:120])
    cases, plan = [], []
    for pi, pg in enumerate(parsed["pages"]):
        layout = LAYOUTS[len(pg)]
        panels = []
        for k, (p, box) in enumerate(zip(pg, layout)):
            en = tr_map.get(p["description"], p["description"])
            pose, hits = choose_pose(en, p["description"])
            aspect = (box[2] * pw) / (box[3] * ph)
            ref = pick_reference(library_dir, pose, aspect)
            desc_en = en if pose != "face" else f"close-up of the face, {en}"
            panels.append(dict(description=desc_en, reference=os.path.abspath(ref), dialogue=p["dialogue"], pose=pose,
                               source_text=p["description"]))
            plan.append(dict(page=pi + 1, panel=k + 1, teks_asli=p["description"], prompt_en=desc_en, pose=pose,
                             kata_kunci=", ".join(hits), dialog=p["dialogue"], referensi=os.path.basename(ref)))
        cases.append(dict(id=f"{story_id}_h{pi + 1}", panels=panels))
    os.makedirs(os.path.dirname(os.path.abspath(cases_json)), exist_ok=True)
    with open(cases_json, "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2, ensure_ascii=False)
    return cases, plan, parsed.get("title")


def run(script, library_dir, out_dir, cfg: GenConfig, translator="auto", variants=("full",), story_id="story",
        device=None, pose_detector=None):
    t0 = time.time()
    if translator == "auto":
        try:
            translator = Translator()
        except Exception as e:
            print("Model terjemahan tidak tersedia:", type(e).__name__, str(e)[:120])
            translator = None
    cases_json = os.path.join(out_dir, "story_cases.json")
    cases, plan, title = script_to_cases(script, library_dir, cases_json, cfg, translator, story_id)
    del translator
    t_plan = time.time() - t0
    rows = run_cases(cases_json, out_dir, cfg, list(variants), pose_detector=pose_detector, device=device)
    elapsed = time.time() - t0
    pages = [os.path.join(out_dir, v, f"{c['id']}_page_s{s}.png") for v in variants for c in cases for s in cfg.seeds]
    timing = dict(total_seconds=round(elapsed, 1), planning_seconds=round(t_plan, 1), pages=len(cases),
                  panels=sum(len(c["panels"]) for c in cases), images=len(rows),
                  seconds_per_page=round(elapsed / max(1, len(cases) * len(cfg.seeds) * len(variants)), 1))
    with open(os.path.join(out_dir, "story_run.json"), "w", encoding="utf-8") as f:
        json.dump(dict(title=title, plan=plan, timing=timing, script=script), f, indent=2, ensure_ascii=False)
    return dict(title=title, plan=plan, pages=pages, timing=timing)
