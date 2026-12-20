# tools/notify_watch.py
import argparse
import json
import os
import secrets
import sys
import time
import urllib.request


def load(path):
    for _ in range(5):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            time.sleep(3)
    return None


def heading_for(cells, idx):
    for c in reversed(cells[:idx]):
        if c["cell_type"] == "markdown":
            for line in "".join(c["source"]).splitlines():
                if line.startswith("#"):
                    return line.lstrip("# ").strip()
    return f"sel {idx}"


def errors(nb):
    out = {}
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        for o in c.get("outputs", []):
            if o.get("output_type") == "error":
                out[i] = (c.get("execution_count"), o.get("ename", ""), o.get("evalue", "")[:300])
    return out


def last_code(nb):
    idx = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and "".join(c["source"]).strip()]
    return idx[-1] if idx else None


def send(topic, email, title, body, dry):
    print(time.strftime("%H:%M"), title, "|", body.replace("\n", " ")[:200], flush=True)
    if dry:
        return
    headers = {"Title": title.encode("ascii", "replace").decode(), "Tags": "computer"}
    if email:
        headers["Email"] = email
    req = urllib.request.Request(f"https://ntfy.sh/{topic}", data=body.encode("utf-8"), headers=headers, method="POST")
    try:
        urllib.request.urlopen(req, timeout=30).read()
    except Exception as e:
        print("gagal mengirim notifikasi:", type(e).__name__, e, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook")
    ap.add_argument("--email", default="")
    ap.add_argument("--topic", default="")
    ap.add_argument("--interval", type=int, default=300)
    ap.add_argument("--stall_minutes", type=int, default=60)
    ap.add_argument("--done_quiet_minutes", type=int, default=10)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")
    topic = a.topic or "genmanga-" + secrets.token_hex(6)
    name = os.path.basename(a.notebook)
    print(f"topik ntfy: {topic} | email: {a.email or '-'} | memantau {a.notebook}", flush=True)
    if a.test:
        send(topic, a.email, "GenManga: tes notifikasi", f"Pemantau {name} aktif. Topik ntfy: {topic}", a.dry)
        return
    nb = load(a.notebook)
    if nb is None:
        sys.exit(f"tidak bisa membaca {a.notebook}")
    seen = set(errors(nb).items())
    end = last_code(nb)
    end_count0 = nb["cells"][end].get("execution_count") if end is not None else None
    nb = None
    last_change, stalled, finishing = os.path.getmtime(a.notebook), False, False
    send(topic, a.email, "GenManga: pemantauan dimulai", f"Memantau {name}. Notifikasi dikirim saat error, selesai, atau macet {a.stall_minutes} menit.", a.dry)
    while True:
        time.sleep(a.interval)
        m = os.path.getmtime(a.notebook)
        if m != last_change:
            last_change, stalled = m, False
            nb = load(a.notebook)
            if nb is None:
                continue
            for i, err in errors(nb).items():
                if (i, err) not in seen:
                    seen.add((i, err))
                    send(topic, a.email, "GenManga: ERROR", f"Tahap: {heading_for(nb['cells'], i)}\n{err[1]}: {err[2]}", a.dry)
                    return
            if end is not None:
                cnt = nb["cells"][end].get("execution_count")
                finishing = cnt is not None and cnt != end_count0
            nb = None
        elif finishing and time.time() - last_change > a.done_quiet_minutes * 60:
            send(topic, a.email, "GenManga: SELESAI", f"Semua sel {name} selesai dijalankan.", a.dry)
            return
        elif not stalled and time.time() - last_change > a.stall_minutes * 60:
            stalled = True
            send(topic, a.email, "GenManga: tidak ada perubahan",
                 f"{name} tidak berubah selama {a.stall_minutes} menit. Cek apakah kernel masih berjalan.", a.dry)


if __name__ == "__main__":
    main()
