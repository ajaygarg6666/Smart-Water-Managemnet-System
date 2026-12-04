"""Extract frozen-backbone features for every split. Does not modify anything in dataset/.
Usage: python training_v2/extract_features.py dinov2s|clip
"""
import sys, os, glob, numpy as np, torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
Image.MAX_IMAGE_PIXELS = None
CLASSES = ["VL", "L", "M", "H"]
SPLITS = ["train", "val", "test", "unseen_species", "source_heldout"]
DATA = os.environ.get("SWAMS_DATA", "dataset")
OUT = os.path.join(os.path.dirname(__file__), "features")

CFG = {
  "dinov2s": dict(hf="facebook/dinov2-small", mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
  "dinov2b": dict(hf="facebook/dinov2-base", mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
  "clip":    dict(hf="openai/clip-vit-base-patch32", mean=(0.4815,0.4578,0.4082), std=(0.2686,0.2613,0.2758)),
}

def load(path, size=224):
    im = Image.open(path)
    im.draft("RGB", (size*2, size*2))          # fast decode of huge JPEGs
    im = im.convert("RGB")
    w, h = im.size; s = size / min(w, h)
    im = im.resize((max(size, round(w*s)), max(size, round(h*s))), Image.BICUBIC)
    w, h = im.size; l, t = (w-size)//2, (h-size)//2
    return im.crop((l, t, l+size, t+size))

class DS(Dataset):
    def __init__(self, items, mean, std): self.items, self.m, self.s = items, np.array(mean,"f"), np.array(std,"f")
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, y = self.items[i]
        a = (np.asarray(load(p), "f")/255 - self.m) / self.s
        return torch.from_numpy(a.transpose(2,0,1).copy()), y

def main(name):
    c = CFG[name]
    from transformers import AutoModel, CLIPModel
    if name == "clip":
        model = CLIPModel.from_pretrained(c["hf"]).eval()
        f = lambda x: model.visual_projection(model.vision_model(pixel_values=x).pooler_output)
    else:
        model = AutoModel.from_pretrained(c["hf"]).eval()
        def f(x):
            h = model(pixel_values=x).last_hidden_state
            return torch.cat([h[:,0], h[:,1:].mean(1)], 1)
    torch.set_num_threads(os.cpu_count())
    for sp in SPLITS:
        items = []
        for k, cl in enumerate(CLASSES):
            for p in sorted(glob.glob(f"{DATA}/{sp}/{cl}/*")): items.append((p, k))
        dl = DataLoader(DS(items, c["mean"], c["std"]), batch_size=32, num_workers=6)
        X, Y = [], []
        with torch.no_grad():
            for i, (x, y) in enumerate(dl):
                z = (f(x) + f(torch.flip(x, [3]))) / 2      # flip-averaged
                X.append(z.numpy()); Y.append(y.numpy())
                print(name, sp, i*32, "/", len(items), flush=True)
        np.savez(f"{OUT}/{name}_{sp}.npz", X=np.concatenate(X), y=np.concatenate(Y),
                 files=np.array([os.path.basename(p) for p,_ in items]))

if __name__ == "__main__":
    main(sys.argv[1])
