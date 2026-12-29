git add -A
git commit -m "pipeline de embedding e busca top-k"
git pushimport numpy as np
from deepface import DeepFace


def embed(path: str):
    try:
        r = DeepFace.represent(img_path=path, model_name="ArcFace",
                               enforce_detection=True, detector_backend="retinaface")
    except ValueError:
        return None
    v = np.array(r[0]["embedding"], dtype=np.float32)
    return v / np.linalg.norm(v)
