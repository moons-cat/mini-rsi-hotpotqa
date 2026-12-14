import hashlib, json, random, re, string
from collections import Counter
from pathlib import Path

D = Path("data")
REV = "1908d6afbbead072334abe2965f91bd2709910ab"
SOURCE = "hotpotqa/hotpot_qa"


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def norm(s):
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def score(pred, gold):
    a, b = norm(pred), norm(gold)
    em = int(a == b)
    if not em and {a, b} & {"yes", "no", "noanswer"}:
        return em, 0
    x, y = a.split(), b.split()
    n = sum((Counter(x) & Counter(y)).values())
    return em, 2 * n / (len(x) + len(y)) if n else 0


def read(context, title):
    if title not in context["title"]:
        return {"error": "unknown title"}
    return list(enumerate(context["sentences"][context["title"].index(title)]))


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare():
    """Rebuild only the committed IDs, verifying source and original sample hashes."""
    import pyarrow.parquet as pq
    import requests

    manifest = load(Path("selection.json"))
    if manifest["source"] != SOURCE or manifest["revision"] != REV:
        raise ValueError("unexpected dataset revision")
    root = D / "expanded"
    root.mkdir(parents=True, exist_ok=True)
    groups = manifest["groups"]
    found = {}
    for remote, expected in manifest["hashes"].items():
        path = D / Path(remote).name
        if not path.exists():
            url = f"https://huggingface.co/datasets/{SOURCE}/resolve/{REV}/{remote}"
            temp = path.with_suffix(".part")
            with requests.get(
                url, stream=True, timeout=(15, 120)
            ) as response, temp.open("wb") as f:
                response.raise_for_status()
                for block in response.iter_content(1024 * 1024):
                    f.write(block)
            if digest(temp) != expected:
                raise ValueError("download hash mismatch")
            temp.replace(path)
        if digest(path) != expected:
            raise ValueError(f"invalid cache: {path}")
        keys = ["test"] if path.name.startswith("validation") else manifest["train"]
        wanted = {i for k in keys for i in groups[k]}
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048):
            for j, uid in enumerate(batch.column("id").to_pylist()):
                if uid in wanted:
                    found[uid] = batch.slice(j, 1).to_pylist()[0]
    if len(found) != 192 or len({norm(x["question"]) for x in found.values()}) != 192:
        raise ValueError("missing or duplicate records")
    for key, ids in groups.items():
        # Reference samples used Windows CRLF, including on Linux replays.
        content = (
            json.dumps([found[i] for i in ids], ensure_ascii=False, indent=2)
            .replace("\n", "\r\n")
            .encode()
        )
        if hashlib.sha256(content).hexdigest() != manifest["samples"][key]:
            raise ValueError(f"selection hash mismatch: {key}")
        (root / f"{key}.json").write_bytes(content)
    save(root / "manifest.json", manifest)


def evidence(steps, support):
    gold = set(support["title"])
    if not gold:
        raise ValueError("empty supporting titles")
    seen = set()
    for step in steps:
        if isinstance(step.get("observation"), list):
            seen.add(step["title"])
    return dict(
        support_titles=sorted(gold),
        doc_recall=len(gold & seen) / len(gold),
        full_coverage=int(gold <= seen),
    )
