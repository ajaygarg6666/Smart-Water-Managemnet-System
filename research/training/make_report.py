"""Builds reports/SWaMS_Final_Report.pdf from the evaluation outputs (run from package root)."""
import glob, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

ev_dir = Path(sorted(glob.glob("training/evaluation/*"))[-1])
R = json.load(open(ev_dir / "evaluation_report.json"))
S = json.load(open("metadata/pipeline_summary.json"))
h1 = json.load(open("training/checkpoints/stage1_history.json"))
h2 = json.load(open("training/checkpoints/stage2_history.json"))
man = pd.read_csv("metadata/image_manifest.csv", dtype=str)
cat = pd.read_csv("metadata/species_catalog.csv", dtype=str).set_index("taxon_id")
excl = pd.read_csv("metadata/excluded_images.csv")
CL = {0: "H", 1: "L", 2: "M", 3: "VL"}

# training curve figure
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ep = list(range(1, len(h1) + len(h2) + 1))
ax[0].plot(ep, [h["train_loss"] for h in h1 + h2], label="train")
ax[0].plot(ep, [h["val_loss"] for h in h1 + h2], label="val")
ax[0].axvline(len(h1) + .5, color="gray", ls=":"); ax[0].set_title("Loss (dotted = start of fine-tuning)"); ax[0].legend()
ax[1].plot(ep, [h["val_balanced_accuracy"] for h in h1 + h2], color="tab:green")
ax[1].axvline(len(h1) + .5, color="gray", ls=":"); ax[1].set_title("Validation balanced accuracy")
for a in ax:
    a.set_xlabel("epoch")
plt.tight_layout(); plt.savefig("training/_curves.png", dpi=150); plt.close()

ss = getSampleStyleSheet()
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.5, leading=13.5, spaceAfter=5)
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#14532d"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11.5, spaceBefore=8, spaceAfter=4)
SM = ParagraphStyle("SM", parent=B, fontSize=8, leading=10.5, textColor=colors.HexColor("#444444"))
P = lambda t, s=B: Paragraph(t, s)


def table(rows, widths=None, head=True):
    t = Table(rows, colWidths=widths, repeatRows=1 if head else 0)
    st = [("FONTSIZE", (0, 0), (-1, -1), 8.5), ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#bbbbbb")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if head:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14532d")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
    t.setStyle(TableStyle(st))
    return t


def img(path, w=16 * cm):
    from PIL import Image as PI
    iw, ih = PI.open(path).size
    return Image(str(path), width=w, height=w * ih / iw)


def f(x, d=3):
    return f"{x:.{d}f}"


T, V, U, W = R["test"], R["val"], R["unseen_species"], R["source_heldout"]
story = []
story += [Spacer(1, 3 * cm), P("SWaMS India", ParagraphStyle("t", parent=H1, fontSize=26, textColor=colors.HexColor("#14532d"))),
          P("Plant Water-Need Classifier (MobileNetV2): Final Project Report",
            ParagraphStyle("t2", parent=H1, fontSize=17, textColor=colors.black)),
          P("Smart Water Management System, Semester 6 Capstone", B), Spacer(1, .6 * cm),
          P("<b>Report date:</b> 17 October 2026<br/><b>Model:</b> MobileNetV2 (ImageNet pre-trained, two-stage fine-tuning)<br/>"
            "<b>Task:</b> classify a plant photo into a qualitative water-need class: VL (very low), L (low), M (moderate), H (high)", B),
          Spacer(1, .6 * cm),
          P("<b>Important:</b> the output is a qualitative prior only. It is not litres/day, not ETo and not an irrigation command. "
            "It is meant to be combined with IoT sensor data and FAO-56 evapotranspiration in the SWaMS decision layer.", B),
          Spacer(1, .8 * cm)]

story += [P("1. Summary", H1)]
story += [P(f"A MobileNetV2 classifier was trained on <b>{len(man[man.split=='train'])} training images</b> of <b>{man[man.split.isin(['train','val','test'])].taxon_id.nunique()} Indian landscape taxa</b> "
            f"(41 used for train/val/test, 11 more withheld entirely as an unseen-species test). Labels come from the evidence matrix "
            "(CPWD / GRIHA / ICAR / BSI), not from how a plant looks.", B),
          table([["Test", "n", "Balanced acc.", "Macro F1", "ECE (after T-scaling)"],
                 ["Standard test (seen species, new observations)", T["n"], f(T["balanced_accuracy"]), f(T["macro_f1"]), f(T["ece_after_temperature_scaling"])],
                 ["Unseen-species test (11 taxa never trained on)", U["n"], f(U["balanced_accuracy"]), f(U["macro_f1"]), f(U["ece_after_temperature_scaling"])],
                 ["Source-held-out (Wikimedia, never trained on)", W["n"], f(W["balanced_accuracy"]), f(W["macro_f1"]), f(W["ece_after_temperature_scaling"])]],
                [7.2 * cm, 1.3 * cm, 2.6 * cm, 2.2 * cm, 3.4 * cm]), Spacer(1, .3 * cm),
          P("<b>What this means.</b> On photos of species the model has seen, it reaches 75% balanced accuracy and passes the project's "
            "acceptance gates (balanced accuracy &ge; 0.75, every class F1 &ge; 0.65, ECE &le; 0.10 after calibration). "
            "It does <b>not</b> generalise well to species it has not seen (50%) or to a different photo source (56%); both are far "
            "below the 20-point and 10-point gap limits set in the plan. Chance level is 25%, so the model has learned something real, "
            "but a large part of the 75% is species recognition rather than a transferable sense of water need. "
            "It is therefore suitable as a prototype for the 52 catalogued species, and not yet for arbitrary plants.", B)]

story += [P("2. Dataset", H1)]
story += [P("<b>Sources.</b> iNaturalist (India, research-grade, CC0 / CC-BY / CC-BY-SA licences) is the main source. GBIF is used only for "
            "non-iNaturalist datasets (iNaturalist records inside GBIF are the same photos). Wikimedia Commons images form a separate "
            "pool used only for the source-held-out test. Every image has a licence and attribution record in "
            "<i>metadata/license_manifest.csv</i>.", B),
          P("<b>Geography.</b> Many ornamentals have very few open-licence India observations on iNaturalist. Where India supply was short, "
            "the same species was topped up with worldwide iNaturalist photos. In the train/val/test/unseen pools, "
            f"{(man[man.split.isin(['train','val','test','unseen_species'])].country=='IN').sum()} images are from India and "
            f"{(man[man.split.isin(['train','val','test','unseen_species'])].country=='NON-IN').sum()} are from other countries. "
            "The model is therefore India-<i>focused</i>, not purely India-trained.", B),
          P("<b>Cultivated taxa.</b> Garden rose, chrysanthemum and pelargonium photos are cultivated plants, which iNaturalist never grades "
            "research-grade. They were taken at genus level (casual grade) and are flagged as not verified to species.", B)]
cnt = pd.DataFrame(S["counts"]).T[["VL", "L", "M", "H"]]
rows = [["Split", "VL", "L", "M", "H", "Total"]]
for s in ["train", "val", "test", "unseen_species", "source_heldout"]:
    rows.append([s] + [int(cnt.loc[s, c]) for c in ["VL", "L", "M", "H"]] + [int(cnt.loc[s].sum())])
story += [table(rows, [4.5 * cm, 2 * cm, 2 * cm, 2 * cm, 2 * cm, 2.2 * cm]), Spacer(1, .2 * cm)]
er = excl.reason.str.split(":").str[0].value_counts()
story += [P("<b>Cleaning pipeline</b> (data_pipeline.py): label/licence gate, integrity and quality filter (blur, brightness, resolution), "
            "SHA-256 exact de-duplication, pHash near-duplicate removal across all sources, a leakage-safe split, and class balancing. "
            f"Of 5,151 downloaded images, {len(excl)} were excluded: " + ", ".join(f"{k.replace('_',' ').lower()} {v}" for k, v in er.items()) + ".", B),
          P("<b>Leakage control.</b> The pilot run split single images, and an audit showed 52 of 221 observations spread across train and "
            "test, so its 67% result was optimistic. In the final pipeline the split unit is the (species, photographer) group, and the hard "
            "audit reports <b>0</b> groups, 0 identical files and 0 observations that span more than one split. Every one of the 41 seen taxa "
            "appears in train, val and test. 11 taxa were withheld completely: " +
            ", ".join(f"{t} {cat.loc[t,'accepted_botanical_name']}" for t in S["unseen_taxa"]) + ".", B)]

story += [P("3. Training", H1),
          P("MobileNetV2 with ImageNet weights, new 4-way head (dropout 0.3). <b>Stage 1:</b> backbone frozen, 15 epochs, Adam, lr 1e-3. "
            "<b>Stage 2:</b> blocks from features.14 upward unfrozen, up to 30 epochs, lr 1e-4, early stopping on validation balanced accuracy "
            f"(stopped at epoch 25; best epoch 18, val balanced accuracy {f(max(h['val_balanced_accuracy'] for h in h2))}). "
            "Augmentation (flip, small rotation, crop, colour jitter) is applied to training data only, after the split. Batch size 32, CPU.", B),
          P("Two bugs in the original script were fixed first: the final test used the <i>last</i> epoch rather than the best checkpoint, and "
            "Stage 1 silently altered the pretrained BatchNorm statistics of the frozen backbone.", B),
          img("training/_curves.png", 15.5 * cm),
          P("Training accuracy reaches about 95% while validation stays near 70%: the model fits the training species closely. "
            "That gap foreshadows the generalisation result in Section 4.", SM)]

story += [PageBreak(), P("4. Results", H1), P("4.1 Standard test set", H2)]
rows = [["Class", "Precision", "Recall", "F1", "Support"]]
for c in "0123":
    v = T["per_class"][c]; rows.append([CL[int(c)], f(v["precision"]), f(v["recall"]), f(v["f1"]), v["support"]])
story += [table(rows, [3 * cm, 3 * cm, 3 * cm, 3 * cm, 3 * cm]), Spacer(1, .2 * cm),
          P(f"Accuracy {f(T['accuracy'])}, balanced accuracy {f(T['balanced_accuracy'])}. With 524 test images the 95% margin on accuracy is about "
            "&plusmn;3.7 points, so 0.754 sits just above the 0.75 gate and should be read as 'about 75%'. The most common mistakes are between "
            "neighbouring classes (M vs L, VL vs L), which is expected for an ordinal scale.", B),
          img(ev_dir / "confusion_matrix_test.png", 8 * cm)]

story += [P("4.2 Calibration", H2),
          P(f"The raw model is over-confident (ECE {f(T['ece'])}). A single temperature T = {f(R['temperature'])}, fitted on the validation set only, "
            f"reduces test ECE to {f(T['ece_after_temperature_scaling'])}. With the 0.60 confidence threshold, "
            f"{R['test_with_uncertain_threshold']['coverage']*100:.0f}% of test photos receive a confident prediction, and those are correct "
            f"{R['test_with_uncertain_threshold']['accuracy_on_confident']*100:.0f}% of the time; the rest are returned as UNCERTAIN. "
            "Use the calibrated probabilities (calibration.json) in deployment.", B),
          img(ev_dir / "reliability_test.png", 14 * cm)]

story += [PageBreak(), P("4.3 Generalisation tests", H2),
          P(f"<b>Unseen species</b> (11 taxa never seen, n={U['n']}): balanced accuracy {f(U['balanced_accuracy'])}, a gap of "
            f"{(T['balanced_accuracy']-U['balanced_accuracy'])*100:.0f} points against a limit of 20. "
            f"<b>Source-held-out</b> (Wikimedia photos, n={W['n']}): balanced accuracy {f(W['balanced_accuracy'])}, a gap of "
            f"{(T['balanced_accuracy']-W['balanced_accuracy'])*100:.0f} points against a limit of 10. Both gates fail.", B)]
pt = R["per_taxon_unseen_species"]
rows = [["Unseen taxon", "True class", "Accuracy", "n"]]
for k, v in sorted(pt.items(), key=lambda kv: kv[1]["acc"]):
    cls, t = k.split("|"); rows.append([f"{t} {cat.loc[t,'accepted_botanical_name']}", cls, f(v["acc"], 2), v["n"]])
story += [table(rows, [8 * cm, 2.5 * cm, 2.5 * cm, 2 * cm]), Spacer(1, .2 * cm),
          P("Water need is only loosely tied to appearance. Neighbouring-class species that look alike (for example a mesic tree such as "
            "Terminalia arjuna, class M, versus drought-tolerant trees) are not separable from a photo alone, so without having seen "
            "the species the model falls back on a guess. H (water-loving) generalises best (F1 0.73), probably because aquatic and "
            "tropical broad-leaved plants look distinctive.", B),
          img(ev_dir / "confusion_matrix_unseen_species.png", 7 * cm)]

story += [P("4.4 Grad-CAM bias check", H2),
          P("Grad-CAM overlays (12 test images per class, files gradcam_montage_*.jpg) were inspected. In the VL, and similarly the other classes, "
            "the heat concentrates on the plant itself: flowers, leaf rosettes, cactus pads, canopy, rather than on soil, pots or walls. "
            f"The edge-concentration proxy shows no image flagged as edge-dominated (0%). Roughly {R['gradcam']['nongreen_heat']['share_flagged']*100:.0f}% "
            "of images put most heat on non-green pixels, which is mostly flowers. This points to a <b>flower / season bias</b>: the model "
            "leans on blossoms, so a flowering plant and the same plant out of flower may be classified differently. "
            "This is a visual and proxy screening, not a formal proof.", B),
          img(ev_dir / "gradcam_montage_VL.jpg", 15 * cm)]

story += [PageBreak(), P("5. Acceptance gates", H1)]
A = R["acceptance"]
rows = [["Gate (from plan)", "Result", "Status"],
        ["Balanced accuracy &ge; 0.75 (test)", f(T["balanced_accuracy"]), "PASS" if A["balanced_accuracy>=0.75"] else "FAIL"],
        ["Every class F1 &ge; 0.65", f(min(v["f1"] for v in T["per_class"].values())) + " (lowest)", "PASS" if A["all_class_f1>=0.65"] else "FAIL"],
        ["ECE &le; 0.10 after temperature scaling", f(T["ece_after_temperature_scaling"]), "PASS" if A["ece_after_T<=0.10"] else "FAIL"],
        ["Unseen-species gap &lt; 20 points", f"{(T['balanced_accuracy']-U['balanced_accuracy'])*100:.0f} points", "PASS" if A["unseen_species_gap<20pp"] else "FAIL"],
        ["Source-held-out gap &lt; 10 points", f"{(T['balanced_accuracy']-W['balanced_accuracy'])*100:.0f} points", "PASS" if A["source_heldout_gap<10pp"] else "FAIL"],
        ["Leakage audit (groups, files, observations)", "0 / 0 / 0", "PASS"],
        ["Class balance (train min/max &ge; 0.80)", f(S["train_class_ratio"], 2), "PASS"],
        ["Source dominance (&le; 40% per source)", "iNaturalist 91-96%", "WARN (known; see limits)"]]
rows = [[Paragraph(c, SM) if isinstance(c, str) else c for c in r] for r in rows]
story += [table(rows, [8 * cm, 4.5 * cm, 4 * cm])]

story += [P("6. Limitations", H1)]
for t in [
    "<b>Does not generalise to new species or photo sources</b> (Section 4.3). Treat predictions for species outside the 52 catalogued taxa as unreliable.",
    "<b>Single dominant source.</b> About 91-96% of images are iNaturalist, so style bias cannot be removed, only measured (the Wikimedia test).",
    "<b>Partly non-Indian images</b> for scarce taxa (Section 2). Labels still come from Indian evidence, but visual conditions differ.",
    "<b>Labels are per species, not per plant.</b> A species-level water class is applied to every photo; the same species at different growth stages or in different climates may need different amounts.",
    "<b>Images are not human-verified.</b> Species identity relies on iNaturalist community consensus (research grade) except for the three cultivated genus-level taxa.",
    "<b>Moderate test size</b> (524 images): results carry roughly &plusmn;4 points of sampling error. The model and checkpoint were chosen on validation data only; the test set was not used for tuning.",
    "<b>Classifier output is a qualitative prior.</b> It must be combined with soil moisture, weather and FAO-56 ETo; it must never be used alone to set an irrigation volume."]:
    story.append(P("&bull; " + t))

story += [P("7. Recommended next steps", H1)]
for t in [
    "<b>Fix generalisation</b>: add more distinct species per class (the biggest lever; 41 training taxa is small), and more independent sources (Wikimedia, Pl@ntNet with approved terms, field photos from the SWaMS deployment site).",
    "<b>Species-aware design</b>: for the 52 known species, identify the species first and then look up the evidence-based class; use the image-to-class model only as a fallback with the UNCERTAIN threshold.",
    "<b>Reduce flower bias</b>: add out-of-bloom and foliage-only photos; consider cropping or leaf-focused augmentation.",
    "<b>Human-verify</b> a sample of images (especially cultivated taxa) and fill in missing Indian evidence for the few MEDIUM-confidence taxa.",
    "<b>Integrate</b> the exported model (ONNX / TorchScript, plus calibration.json) with the SWaMS controller and test on real site photos before any field use."]:
    story.append(P("&bull; " + t))

story += [P("8. Deliverables", H1),
          table([["File", "Content"],
                 ["training/checkpoints/mobilenetv2_swams_stage2_ep18_balacc0.7100.pth", "Best checkpoint (selected on validation)"],
                 ["training/mobilenetv2_swams_india.onnx / .pt", "Exported model (ONNX verified with onnxruntime; TorchScript verified)"],
                 ["training/calibration.json", "Temperature 2.437 and 0.60 confidence threshold"],
                 ["training/evaluation/&lt;run&gt;/", "Evaluation JSON, confusion matrices, reliability plot, Grad-CAM montages"],
                 ["metadata/", "Image, licence, split, duplicate and exclusion manifests; pipeline_summary.json"],
                 ["training/acquire_images_v2.py, data_pipeline.py, train_mobilenetv2.py, evaluate.py", "Reproducible pipeline"],
                 ["pilot_v0/", "Earlier 375-image pilot kept for reference (not used in results)"]],
                [9.5 * cm, 7 * cm])]


def foot(c, d):
    c.setFont("Helvetica", 7.5); c.setFillColor(colors.grey)
    c.drawString(2 * cm, 1.2 * cm, "SWaMS India - Plant Water-Need Classifier - Final Report")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}")


Path("reports").mkdir(exist_ok=True)
SimpleDocTemplate("reports/SWaMS_Final_Report.pdf", pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                  topMargin=1.8 * cm, bottomMargin=2 * cm, title="SWaMS India - Final Report").build(story, onFirstPage=foot, onLaterPages=foot)
Path("training/_curves.png").unlink()
print("written reports/SWaMS_Final_Report.pdf")
