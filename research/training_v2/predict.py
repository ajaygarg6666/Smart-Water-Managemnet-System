"""SWaMS plant water-need prediction: DINOv2-base (frozen) + logistic-regression head.
Usage:  python training_v2/predict.py photo1.jpg photo2.jpg ...
Output: class (VL/L/M/H), all 4 probabilities, or UNCERTAIN if max prob < 0.60.
Needs: torch, transformers, pillow, numpy.  First run downloads facebook/dinov2-base (~330 MB)."""
import os, sys, json, numpy as np, torch
from PIL import Image
from transformers import AutoModel
Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
MEAN, STD, THRESH = np.array([0.485, 0.456, 0.406], "f"), np.array([0.229, 0.224, 0.225], "f"), 0.60

def load_image(path, size=224):                       # identical to extract_features.py
    im = Image.open(path); im.draft("RGB", (size*2, size*2)); im = im.convert("RGB")
    w, h = im.size; s = size / min(w, h)
    im = im.resize((max(size, round(w*s)), max(size, round(h*s))), Image.BICUBIC)
    w, h = im.size; l, t = (w-size)//2, (h-size)//2
    return im.crop((l, t, l+size, t+size))

class SWaMSPredictor:
    def __init__(self):
        self.model = AutoModel.from_pretrained("facebook/dinov2-base").eval()
        h = np.load(f"{HERE}/swams_head.npz")
        self.W, self.b, self.T, self.classes = h["W"], h["b"], float(h["T"]), list(h["classes"])

    @torch.no_grad()
    def features(self, x):                              # x: (B,3,224,224)
        def f(t):
            o = self.model(pixel_values=t).last_hidden_state
            return torch.cat([o[:, 0], o[:, 1:].mean(1)], 1)
        z = ((f(x) + f(torch.flip(x, [3]))) / 2).numpy()    # flip-averaged
        return z / np.linalg.norm(z, axis=1, keepdims=True)

    def predict(self, paths):
        x = np.stack([(np.asarray(load_image(p), "f")/255 - MEAN)/STD for p in paths]).transpose(0, 3, 1, 2)
        logits = self.features(torch.from_numpy(x.copy())) @ self.W.T + self.b
        p = np.exp(logits/self.T - (logits/self.T).max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        out = []
        for path, pi in zip(paths, p):
            k = int(pi.argmax())
            out.append(dict(file=os.path.basename(path), prediction=self.classes[k] if pi[k] >= THRESH else "UNCERTAIN",
                            top_class=self.classes[k], confidence=round(float(pi[k]), 3),
                            probabilities={c: round(float(v), 3) for c, v in zip(self.classes, pi)}))
        return out

if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    print(json.dumps(SWaMSPredictor().predict(sys.argv[1:]), indent=2))
