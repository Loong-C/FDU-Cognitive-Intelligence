"""Copy tokenizer assets from the installed base model and verify its manifest."""

import json
import shlex
from pathlib import Path

from verify_base import MODEL, ROOT, command, encoded, publish
from final_eval import sha


ASSETS = {"chat_template.jinja", "config.json", "tokenizer.json", "tokenizer_config.json",
          "special_tokens_map.json", "added_tokens.json"}
DEST = ROOT / "outputs/general_nli/backend/tokenizer"
KNOWN_MANIFEST = "9956bbc4593869ca74d607bfcd31335760aa1950cb6f297f33ea3f0b1537f096"


def main():
    record = DEST / "verified_download.json"
    blob = record.read_bytes() if record.exists() else command("cat " + MODEL + "/verified_download.json")
    if sha(blob) != KNOWN_MANIFEST:
        raise ValueError("Unexpected server model manifest")
    publish(record, blob)
    manifest = json.loads(blob)
    files = {entry["Path"]:entry for entry in manifest["files"] if entry["Path"] in ASSETS}
    if not {"config.json", "tokenizer.json", "tokenizer_config.json"} <= files.keys():
        raise ValueError("Missing tokenizer assets from the original manifest")
    for name, entry in sorted(files.items()):
        path = DEST / name
        data = path.read_bytes() if path.is_file() else command("cat -- " + shlex.quote(MODEL + "/" + name))
        if len(data) != entry["Size"] or sha(data) != entry["Sha256"]:
            raise ValueError("Tokenizer asset differs from its manifest: " + name)
        publish(path, data)
        print(name, len(data), flush=True)
    publish(DEST / "verified_assets.json", encoded({name:entry["Sha256"] for name,entry in files.items()}))


if __name__ == "__main__":
    main()
