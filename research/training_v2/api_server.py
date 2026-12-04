"""SWaMS prediction API. Wraps predict.py unchanged (same model, same accuracy).
Run (from package root):  uvicorn training_v2.api_server:app --host 0.0.0.0 --port 8000
   or:                    python training_v2/api_server.py
Endpoints:
  GET  /health   -> {"status": "ok"}
  POST /predict  -> multipart field "file" (one image) -> class + probabilities
"""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from predict import SWaMSPredictor

app = FastAPI(title="SWaMS plant water-need API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
predictor = None

@app.on_event("startup")
def _load():
    global predictor
    predictor = SWaMSPredictor()          # loads DINOv2-base once

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": predictor is not None}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    suffix = os.path.splitext(file.filename or "")[1] or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as t:
        t.write(data); path = t.name
    try:
        r = predictor.predict([path])[0]
    except Exception as e:
        raise HTTPException(422, f"Could not read image: {e}")
    finally:
        os.remove(path)
    r["file"] = file.filename
    return r

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
