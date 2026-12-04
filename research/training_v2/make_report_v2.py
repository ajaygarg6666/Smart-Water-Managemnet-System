"""Builds figures + reports/SWaMS_v2_Report.pdf from results.json."""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image

H = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(H, "..", "reports")
FIG = f"{R}/figures_v2"
os.makedirs(FIG, exist_ok=True)
res = json.load(open(f"{H}/results.json"))
CL = ["VL", "L", "M", "H"]
OLD = dict(test=0.754, unseen_species=0.498, source_heldout=0.558)      # from training/ (MobileNetV2) run
SMALL = dict(test=0.863, unseen_species=0.591, source_heldout=0.748)    # results_dinov2s_final.json
NEW = {k: res[k]["bal_acc"] for k in ["test", "unseen_species", "source_heldout"]}
NAMES = {"test": "Test\n(seen species)", "unseen_species": "Unseen\nspecies", "source_heldout": "Source-held-out\n(Wikimedia)"}
BLUE, GREY, LIGHT = "#1f5fa8", "#8a8f98", "#b9c7d9"

# ---------------- figures
fig, ax = plt.subplots(figsize=(7.2, 3.4))
x = np.arange(3); w = .26
for i, (lab, d, c) in enumerate([("MobileNetV2 (old)", OLD, GREY), ("DINOv2-small", SMALL, LIGHT), ("DINOv2-base (final)", NEW, BLUE)]):
    v = [d[k] for k in NAMES]
    b = ax.bar(x + (i - 1) * w, v, w, label=lab, color=c)
    for r, val in zip(b, v):
        ax.text(r.get_x() + r.get_width() / 2, val + .01, f"{val:.2f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(list(NAMES.values()), fontsize=9)
ax.set_ylim(0, 1.05); ax.set_ylabel("Balanced accuracy")
ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=3, bbox_to_anchor=(1, 1.13))
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(f"{FIG}/comparison.png", dpi=200); plt.close()

fig, axs = plt.subplots(1, 3, figsize=(9, 3.1))
for a, k in zip(axs, ["test", "unseen_species", "source_heldout"]):
    conf = np.array(res[k]["confusion"], float)
    cmn = conf / conf.sum(1, keepdims=True)
    a.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            a.text(j, i, f"{cmn[i, j] * 100:.0f}%", ha="center", va="center", fontsize=8, color="white" if cmn[i, j] > .55 else "black")
    a.set_xticks(range(4)); a.set_xticklabels(CL); a.set_yticks(range(4)); a.set_yticklabels(CL)
    a.set_title(NAMES[k].replace("\n", " "), fontsize=9); a.set_xlabel("Predicted", fontsize=8); a.set_ylabel("True", fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/confusion.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(7.2, 1.7)); ax.axis("off")
steps = ["Plant photo", "Resize 224px\ncentre crop", "DINOv2-base\n(frozen, 86M)", "1536 numbers\n(+ mirror avg)",
         "Logistic\nregression", "Temperature\nscaling", "VL / L / M / H\nor UNCERTAIN"]
for i, s in enumerate(steps):
    hi = i in (2, 4)
    ax.text(i, 0, s, ha="center", va="center", fontsize=7.5, color="white" if hi else "black",
            bbox=dict(boxstyle="round,pad=.45", fc=BLUE if hi else "#eef2f8", ec=BLUE, lw=.8))
    if i < len(steps) - 1:
        ax.annotate("", xy=(i + .5, 0), xytext=(i + .36, 0), arrowprops=dict(arrowstyle="->", color=GREY))
ax.set_xlim(-.6, len(steps) - .4); ax.set_ylim(-.5, .5)
plt.tight_layout(); plt.savefig(f"{FIG}/pipeline.png", dpi=200); plt.close()

# ---------------- PDF
ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13.5, spaceAfter=5)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=15, textColor=colors.HexColor(BLUE), spaceBefore=10, spaceAfter=6)
small = ParagraphStyle("s", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#555555"))
P = lambda t, s=body: Paragraph(t, s)

def tbl(data, widths):
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(BLUE)), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#c8ccd2")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f6f9")])]))
    return t

def recall(k):
    c = np.array(res[k]["confusion"], float)
    return np.diag(c) / c.sum(1)

f3 = lambda v: f"{v:.3f}"
T, U, S = res["test"], res["unseen_species"], res["source_heldout"]
gu, gs = res["gaps"]["unseen"] * 100, res["gaps"]["source"] * 100
ru = recall("unseen_species")
LBL = {"val": "validation", "test": "test", "unseen_species": "unseen species", "source_heldout": "source-held-out"}

E = [P("SWaMS India — Plant Water-Need Classifier v2", ParagraphStyle("t", parent=ss["Title"], fontSize=21, textColor=colors.HexColor(BLUE))),
     P("Model report for the team: how it works, what it achieves, and where it fails",
       ParagraphStyle("st", parent=body, fontSize=11, textColor=colors.HexColor("#555555"))), Spacer(1, 6)]

E += [P("1. Summary", h1),
      P(f"We replaced the MobileNetV2 classifier with a <b>frozen DINOv2-base</b> image model plus a small <b>logistic-regression head</b>. "
        f"On species the model has seen, balanced accuracy rose from 0.754 to <b>{T['bal_acc']:.3f}</b>. On a Wikimedia source never used in training it rose from 0.558 to <b>{S['bal_acc']:.3f}</b>. "
        f"On plant species it has never seen it rose from 0.498 to <b>{U['bal_acc']:.3f}</b>, which is better but <b>still weak</b>."),
      Image(f"{FIG}/comparison.png", width=16 * cm, height=16 * cm * 3.4 / 7.2),
      tbl([["Result (balanced accuracy)", "Old MobileNetV2", "DINOv2-small", "DINOv2-base (final)"]] +
          [[NAMES[k].replace("\n", " "), f"{OLD[k]:.3f}", f"{SMALL[k]:.3f}", f"{NEW[k]:.3f}"] for k in NAMES],
          [6 * cm, 3.4 * cm, 3.4 * cm, 3.8 * cm]),
      Spacer(1, 4),
      P(f"<b>Honest bottom line.</b> The model is reliable for plants like those in the training set (about {T['confident_bal_acc'] * 100:.0f}% correct on its confident answers) and reasonably robust to a new photo source. "
        f"For a species it has never seen it is right about two times in three. The two generalisation gates are still missed: unseen-species gap {gu:.0f} points (limit 20) and source gap {gs:.0f} points (limit 10).")]

E += [P("2. How the model works", h1),
      P("A photo cannot directly show how much water a plant needs. The model learns it indirectly: plants of the same water class tend to look alike "
        "(thick succulent leaves for very low, broad soft leaves for high). It works in two parts, and only the second part is trained:"),
      Image(f"{FIG}/pipeline.png", width=16.5 * cm, height=16.5 * cm * 1.7 / 7.2),
      P("<b>Part 1 - Feature extractor (DINOv2-base, frozen).</b> DINOv2 is a vision model from Meta, pretrained on about 142 million images without labels. "
        "It turns any photo into a list of 1,536 numbers describing what the image shows. We never change it. The photo is resized so its short side is 224 px, "
        "centre-cropped, and the numbers are averaged between the photo and its mirror image (a cheap trick that makes the result more stable)."),
      P("<b>Part 2 - Classifier head (trained by us).</b> Multinomial logistic regression turns the 1,536 numbers into four scores for VL, L, M and H. "
        "It trains in seconds on a CPU and classes are weighted equally. The regularisation strength (C = 10) was chosen using <i>leave-species-out cross-validation</i>: "
        "the training species are split into 5 groups and the model is always tested on species it was not trained on, which rewards settings that generalise."),
      P(f"<b>Calibration.</b> The scores are divided by a temperature T = {res['selected']['T']:.2f} (fitted on the validation set) so that confidence is meaningful on seen species. "
        "<b>UNCERTAIN rule:</b> if the top probability is below 0.60 the app should say UNCERTAIN instead of guessing."),
      P("<b>Why this beats fine-tuning MobileNetV2.</b> With about 2,000 training images from 41 species, a fine-tuned network memorises species "
        "(training accuracy 95%, validation 70%). A frozen model pretrained on 142 M images has little to memorise, so only a small head is learned. "
        "It also trains in minutes on a CPU instead of hours.")]

E += [P("3. Data and evaluation protocol", h1),
      tbl([["Set", "Images", "Meaning"],
           ["train", "2,053", "41 species; used to fit the head"],
           ["val", "512", "Same species; used for temperature and model choice"],
           ["test", "524", "Same species, different observers (no leakage)"],
           ["unseen_species", "991", "11 species never seen in training"],
           ["source_heldout", "584", "Wikimedia photos, a source never used in training"]], [3.3 * cm, 2 * cm, 11 * cm]),
      Spacer(1, 4),
      P("All splits were made earlier (see the dataset report) at observer and species-group level, so no photo, near-duplicate or observation is shared between splits. "
        "<b>Model selection used only validation and cross-validation on train.</b> The unseen and source-held-out sets were scored after the choice was made. "
        "We compared DINOv2-small, CLIP ViT-B/32, DINOv2-base and combinations; DINOv2-base had the best validation and species-CV score. "
        "Metric: balanced accuracy (mean recall over the four classes).")]

E += [P("4. Detailed results (final model)", h1),
      tbl([["Set", "Bal. acc", "Macro-F1", "ECE", "Answered at 0.60+", "Acc. on answered"]] +
          [[LBL[k], f3(res[k]["bal_acc"]), f3(res[k]["macro_f1"]), f3(res[k]["ece"]), f"{res[k]['confident_coverage'] * 100:.0f}%", f3(res[k]["confident_bal_acc"])]
           for k in ["val", "test", "unseen_species", "source_heldout"]],
          [3.6 * cm, 2.2 * cm, 2.2 * cm, 2 * cm, 3.4 * cm, 3.2 * cm]),
      P("ECE = expected calibration error (lower is better). 'Answered' = share of photos where the model is at least 60% confident.", small),
      Image(f"{FIG}/confusion.png", width=17 * cm, height=17 * cm * 3.1 / 9),
      tbl([["Recall per class", "VL", "L", "M", "H"]] +
          [[LBL[k]] + [f"{v:.2f}" for v in recall(k)] for k in ["test", "unseen_species", "source_heldout"]],
          [5 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm]),
      Spacer(1, 4),
      P("<b>Reading the results.</b>"),
      P("- <b>Seen species:</b> strong and well calibrated (ECE 0.013). The main confusion is between neighbouring classes (L vs M).<br/>"
        "- <b>Source shift:</b> accuracy drops 11 points on Wikimedia photos; most errors are again neighbouring classes.<br/>"
        f"- <b>Unseen species:</b> VL and H are recognised well (recall {ru[0]:.2f} and {ru[3]:.2f}) because they look distinctive. "
        f"L and M are mostly confused with each other (recall {ru[1]:.2f} and {ru[2]:.2f}), which is close to a coin flip. "
        f"The model is also <b>overconfident</b> on unseen species (ECE {U['ece']:.2f}): a high confidence on an unfamiliar plant should not be trusted, "
        "and the 0.60 threshold removes only about 10% of those cases.")]

E += [P("5. Limitations (please read before presenting)", h1),
      P("- <b>Unseen species is the weak spot.</b> Only 41 species are in training, and water need is a property of the species rather than of the photo. "
        "More species per class is the single biggest lever; a different classifier did not help (we tried species-balanced weights, PCA and SVM).<br/>"
        f"- <b>Gates not met:</b> unseen-species gap {gu:.0f} points (limit 20); source-held-out gap {gs:.0f} points (limit 10). "
        "The gaps did not shrink because seen-species accuracy rose as fast as unseen-species accuracy.<br/>"
        "- <b>Data bias:</b> about 44% of images are not from India; iNaturalist provides 91-96% of images; flowers are over-represented (see the earlier bias report). These apply to the new model too.<br/>"
        "- <b>Qualitative output only:</b> the class is a prior for the irrigation logic, not litres per day or an irrigation command.<br/>"
        "- <b>Model size:</b> DINOv2-base is about 86 M parameters (~330 MB), roughly 25x MobileNetV2. It must run on the phone or a server. "
        "The ESP32 cannot run it and should receive only the class and confidence.<br/>"
        "- <b>Not yet done:</b> mobile export (ONNX / TFLite) and on-phone speed testing. DINOv2-small (22 M parameters, unseen 0.59) is the lighter fallback.")]

E += [P("6. Using the model and reproducing the results", h1),
      P("<font face='Courier' size=8.5>pip install torch transformers pillow numpy<br/>python training_v2/predict.py photo.jpg</font>"),
      P("Output is JSON with the class, all four probabilities and UNCERTAIN when confidence is below 0.60. "
        "A check of the saved head on 48 test photos through this script gave 0.92 top-class accuracy, consistent with the 0.93 full-test result. "
        "Full re-run instructions and a file map are in <font face='Courier'>training_v2/README_v2.md</font>. "
        "Cached features are included, so training the head, evaluating and rebuilding this report take about a minute."),
      P("<b>Suggested next steps:</b> (1) add more species and a second independent image source; (2) export the backbone to ONNX/TFLite and measure speed on the target phone; "
        "(3) for deployment, retrain the head on train + val - the unseen-species score then no longer applies; (4) add a human-verified sample of photos; "
        "(5) have the app show the probabilities, not only the class.")]

def foot(c, d):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(colors.HexColor("#777777"))
    c.drawString(2 * cm, 1.2 * cm, "SWaMS India - Plant Water-Need Classifier v2")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}"); c.restoreState()

out = f"{R}/SWaMS_v2_Report.pdf"
SimpleDocTemplate(out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm,
                  title="SWaMS India v2 Report").build(E, onFirstPage=foot, onLaterPages=foot)
print("wrote", out)
