import sys
from pathlib import Path
import numpy as np
from src.embed import embed

EXT = {".jpg", ".jpeg", ".png", ".webp"}


def main(query_path, cand_dir="data/candidates", k=5):
    q = embed(query_path)
    if q is None:
        print("nenhum rosto na query")
        return
    names, vecs = [], []
    for p in sorted(Path(cand_dir).glob("*")):
        if p.suffix.lower() not in EXT:
            continue
        v = embed(str(p))
        if v is None:
            print(f"[skip] sem rosto: {p.name}")
            continue
        names.append(p.name)
        vecs.append(v)
    if not names:
        print("nenhum candidato valido")
        return
    scores = np.stack(vecs) @ q
    for i in np.argsort(-scores)[:k]:
        print(f"{scores[i]:.3f}  {names[i]}")


if __name__ == "__main__":
    main(sys.argv[1])
