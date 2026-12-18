"""Decode the G3 samples as main.generate_samples does (publishers'
environment) and as the raw decode does; record which differ.

Usage: pub_decode_g3.py REMDM_CODE G3_SAMPLES_DIR OUT.json
"""

import json
import os
import pathlib
import sys
import types

os.environ["HF_HUB_OFFLINE"] = "1"


def main() -> None:
    code, root, out = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3]
    sys.path.insert(0, code)
    sys.modules.setdefault("models.dimamba", types.ModuleType("models.dimamba"))
    import dataloader
    import torch
    import transformers

    tok = dataloader.get_tokenizer(
        types.SimpleNamespace(data=types.SimpleNamespace(tokenizer_name_or_path="gpt2"))
    )
    raw = transformers.AutoTokenizer.from_pretrained("gpt2")
    result = {}
    for variant in ("published", "fp64-nucleus"):
        entries = []
        for path in root.glob(f"{variant}/chunk-*[0-9].json"):
            chunk = int(path.stem.split("-")[1])
            for i, row in enumerate(json.loads(path.read_text())["tokens"]):
                a = tok.batch_decode(torch.tensor(row)[None])[0]
                b = raw.decode(row, clean_up_tokenization_spaces=False)
                entries.append(
                    {"chunk": chunk, "row": i, "differs": a != b, "publisher_text": a}
                )
        result[variant] = entries
    pathlib.Path(out).write_text(json.dumps(result))


if __name__ == "__main__":
    main()
