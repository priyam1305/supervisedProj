"""
app.py  -  MediScan AI  |  Doctor workstation (Streamlit)

Image-matching disease prediction:  compare two scans, get a diagnosis for each
(e.g. Pneumonia / Normal) and a similarity score between them.

Run:  streamlit run app.py
"""
from __future__ import annotations

import html
from datetime import datetime

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

import viz3d
from config import DATASETS, PROJECT_NAME, PROJECT_SUBTITLE, SEVERITY, class_info
from image_match import DiagnosticEngine, is_trained, load_metrics
from report import build_pdf

st.set_page_config(page_title=f"{PROJECT_NAME} | Clinical Imaging Workstation", page_icon="🩺",
                   layout="wide", initial_sidebar_state="expanded")

# ===================================================================== CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input { font-family: 'Inter', 'Segoe UI', sans-serif !important; }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.stApp { background: radial-gradient(1200px 600px at 100% -10%, #d9f3f1 0%, rgba(217,243,241,0) 60%),
                      radial-gradient(900px 500px at -10% 10%, #e3e8ff 0%, rgba(227,232,255,0) 55%), #f4f8fb; }
.block-container { padding-top: 1.2rem; max-width: 1400px; }

/* sidebar */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0b2545 0%, #13315c 100%); }
[data-testid="stSidebar"] * { color: #e6eefb; }
[data-testid="stSidebar"] .stRadio label { padding: 6px 10px; border-radius: 10px; }
[data-testid="stSidebar"] .stRadio label:hover { background: rgba(255,255,255,.08); }
[data-testid="stSidebar"] input, [data-testid="stSidebar"] [data-baseweb="select"] * { color: #0b2545 !important; }
[data-testid="stSidebar"] [data-testid="stExpander"] { background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.12); border-radius: 12px; }
.brand { display:flex; align-items:center; gap:12px; margin: 4px 0 14px 0; }
.brand .logo { width:44px; height:44px; border-radius:14px; background: linear-gradient(135deg,#14b8a6,#6366f1);
               display:flex; align-items:center; justify-content:center; font-size:24px; box-shadow:0 6px 18px rgba(20,184,166,.45); }
.brand b { font-size:20px; letter-spacing:.3px; color:#fff; } .brand span { font-size:11px; color:#9fb3d1; display:block; margin-top:-2px; }

/* top status bar */
.topbar { display:flex; justify-content:space-between; align-items:center; background:#fff; border:1px solid #e2e8f0; border-radius:16px;
          padding:10px 18px; box-shadow:0 4px 18px rgba(11,37,69,.06); margin-bottom:18px; font-size:13px; color:#475569; }
.topbar .dot { display:inline-block; width:9px; height:9px; border-radius:50%; background:#22c55e; margin-right:6px; box-shadow:0 0 0 4px rgba(34,197,94,.2); }
.pill { display:inline-block; padding:3px 11px; border-radius:999px; background:#ccfbf1; color:#0f766e; font-weight:600; font-size:12px; margin-left:6px; }

/* hero */
.hero h1 { font-size:46px; line-height:1.05; font-weight:800; color:#0b2545; margin:6px 0 10px 0; }
.hero h1 span { background: linear-gradient(90deg,#0d9488,#6366f1); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.hero p { color:#475569; font-size:16px; max-width:560px; }
.ecg { width:100%; max-width:560px; height:70px; margin-top:6px; }
.ecg path { fill:none; stroke:#14b8a6; stroke-width:2.6; stroke-linecap:round; stroke-linejoin:round; stroke-dasharray:1000; stroke-dashoffset:1000; animation: ecg 3.4s linear infinite; }
@keyframes ecg { 0% { stroke-dashoffset:1000; } 70% { stroke-dashoffset:0; } 100% { stroke-dashoffset:-60; } }

/* cards */
.card { background:#fff; border:1px solid #e2e8f0; border-radius:18px; padding:18px 20px; box-shadow:0 6px 22px rgba(11,37,69,.06); height:100%; }
.card:hover { box-shadow:0 10px 30px rgba(11,37,69,.12); transform: translateY(-2px); transition: all .2s; }
.card .ic { font-size:30px; } .card h4 { margin:6px 0 0 0; color:#0b2545; font-size:17px; } .card small { color:#64748b; }
.kpi { font-size:26px; font-weight:800; color:#0f766e; } .kpi-l { font-size:11px; color:#64748b; text-transform:uppercase; letter-spacing:.6px; }
.step { background:#fff; border:1px dashed #94d6d1; border-radius:16px; padding:14px; text-align:center; font-size:13px; color:#334155; }
.step b { display:block; color:#0f766e; font-size:12px; letter-spacing:1px; }
.section-title { font-size:20px; font-weight:700; color:#0b2545; margin:18px 0 8px 0; display:flex; align-items:center; gap:8px; }
.section-title:before { content:''; width:6px; height:22px; border-radius:4px; background:linear-gradient(#14b8a6,#6366f1); }

/* patient banner + verdict */
.patient { display:flex; gap:26px; flex-wrap:wrap; background:linear-gradient(90deg,#0b2545,#164e63); color:#fff; border-radius:16px; padding:14px 22px; margin-bottom:14px; }
.patient div small { display:block; color:#93c5fd; font-size:10.5px; text-transform:uppercase; letter-spacing:.8px; } .patient div b { font-size:15px; }
.verdict { border-radius:16px; padding:16px 20px; margin:8px 0 6px 0; }
.verdict .t { font-size:11px; text-transform:uppercase; letter-spacing:1px; font-weight:700; opacity:.75; }
.verdict .m { font-size:28px; font-weight:800; line-height:1.15; margin:2px 0; } .verdict .s { font-size:13px; opacity:.85; }
.simbox { border-radius:18px; padding:18px 22px; background:#fff; border:1px solid #e2e8f0; box-shadow:0 6px 22px rgba(11,37,69,.06); }
.simbox .big { font-size:26px; font-weight:800; color:#0b2545; }
.disclaimer { font-size:12px; color:#7c2d12; background:#fff7ed; border:1px solid #fed7aa; padding:10px 14px; border-radius:12px; margin-top:14px; }
div[data-testid="stFileUploader"] section { border:2px dashed #5eead4; background:#f0fdfa; border-radius:16px; }
.stButton > button[kind="primary"] { background: linear-gradient(90deg,#0d9488,#4f46e5); border:0; border-radius:14px; padding:.7rem 1.6rem; font-weight:700; box-shadow:0 8px 20px rgba(79,70,229,.3); }
.stTabs [data-baseweb="tab"] { font-weight:600; }
</style>
""", unsafe_allow_html=True)

PAGES = ["🏠 Dashboard", "🩺 Diagnosis Workstation", "📊 Model Lab", "🧊 3D Explorer", "📚 Syllabus Map"]
E = html.escape


@st.cache_resource(show_spinner="Loading diagnostic model ...")
def get_engine(key: str) -> DiagnosticEngine:
    return DiagnosticEngine(key)


def section(title: str):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def need_training(key: str) -> bool:
    if is_trained(key):
        return False
    st.error(f"No trained model for **{DATASETS[key]['title']}** yet. Run in a terminal:  "
             f"`python train_model.py --datasets {key}`")
    return True


# =================================================================== sidebar
with st.sidebar:
    st.markdown(f'<div class="brand"><div class="logo">🩺</div><div><b>{PROJECT_NAME}</b>'
                f'<span>Clinical Imaging Workstation</span></div></div>', unsafe_allow_html=True)
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.markdown("&nbsp;")
    with st.expander("🧑‍⚕️ Patient record", expanded=True):
        st.text_input("Patient name", key="p_name", placeholder="e.g. Rahul Kumar")
        st.text_input("Patient ID", key="p_id", placeholder="e.g. P-20931")
        c1, c2 = st.columns(2)
        c1.number_input("Age", 0, 120, 40, key="p_age")
        c2.selectbox("Sex", ["Male", "Female", "Other"], key="p_sex")
        st.text_input("Referring doctor", key="p_doc", placeholder="Dr. ...")
    with st.expander("⚙️ Advanced"):
        threshold = st.slider("Positive-class threshold", 0.10, 0.90, 0.50, 0.05,
                              help="For binary modalities (Pneumonia, Haemorrhage): probability above which the scan is flagged.")
        heat_on = st.toggle("AI attention map (explainability)", value=True)
        grid_n = st.select_slider("Attention-map resolution", [4, 6, 8], value=6)
    st.caption("⚠️ Educational prototype - not a medical device.")

patient = dict(name=st.session_state.get("p_name", ""), pid=st.session_state.get("p_id", ""),
               age=st.session_state.get("p_age", 40), sex=st.session_state.get("p_sex", "Male"),
               doctor=st.session_state.get("p_doc", ""))

# top status bar
n_ready = sum(is_trained(k) for k in DATASETS)
st.markdown(f"""<div class="topbar"><div><span class="dot"></span><b>System online</b>
  <span class="pill">{n_ready}/{len(DATASETS)} models ready</span></div>
  <div>{PROJECT_SUBTITLE}</div><div>🕒 {datetime.now():%a, %d %b %Y}</div></div>""", unsafe_allow_html=True)


# ================================================================= DASHBOARD
if page == PAGES[0]:
    l, r = st.columns([1.15, 1])
    with l:
        st.markdown("""<div class="hero"><h1>AI-assisted <span>image matching</span> for disease prediction</h1>
        <p>Upload two scans. MediScan AI extracts deep ResNet50 features, classifies each scan with the best
        supervised-learning model, tells you whether the patient shows <b>pneumonia</b> (or another finding),
        and measures how similar the two scans are.</p>
        <svg class="ecg" viewBox="0 0 600 80" preserveAspectRatio="none"><path pathLength="1000"
        d="M0 42 H110 l10 -7 l10 7 H190 l8 10 l12 -46 l12 62 l9 -26 H300 l12 -11 l14 11 H410 l8 10 l12 -46 l12 62 l9 -26 H600"/></svg></div>""",
                    unsafe_allow_html=True)
    with r:
        components.html(viz3d.rotating_html(viz3d.hero_helix(380), speed=0.006), height=390)

    section("Imaging modalities")
    cols = st.columns(len(DATASETS))
    for col, (k, sp) in zip(cols, DATASETS.items()):
        m = load_metrics(k)
        kp = (f'<div class="kpi">{m["test"]["accuracy"] * 100:.0f}%</div><div class="kpi-l">test accuracy · AUC {m["test"]["roc_auc"]:.2f}</div>'
              if m else '<div class="kpi" style="color:#94a3b8">-</div><div class="kpi-l">not trained yet</div>')
        col.markdown(f'<div class="card"><div class="ic">{sp["icon"]}</div><h4>{sp["title"]}</h4>'
                     f'<small>{sp["condition"]}</small><div style="height:10px"></div>{kp}'
                     f'<div class="kpi-l" style="margin-top:6px">{m["model"] if m else ""}</div></div>', unsafe_allow_html=True)

    section("How it works")
    steps = [("01", "Upload scans", "X-ray / MRI / CT / US"), ("02", "Deep features", "ResNet50 → 2048-d vector"),
             ("03", "Preprocess", "StandardScaler → PCA"), ("04", "Supervised model", "SVM · RF · Stacking ..."),
             ("05", "Diagnosis + match", "Class, confidence, similarity")]
    for c, (n, t, d) in zip(st.columns(5), steps):
        c.markdown(f'<div class="step"><b>STEP {n}</b><span style="font-size:15px;font-weight:700;color:#0b2545">{t}</span><br>{d}</div>',
                   unsafe_allow_html=True)
    st.markdown('<div class="disclaimer"><b>Important:</b> models are trained on small public Kaggle subsets for a course project. '
                'Outputs are decision-support demonstrations, not clinical diagnoses.</div>', unsafe_allow_html=True)


# ============================================================== DIAGNOSIS
elif page == PAGES[1]:
    section("Diagnosis workstation")
    keys = list(DATASETS)
    ds = st.selectbox("Imaging modality", keys, format_func=lambda k: f"{DATASETS[k]['icon']}  {DATASETS[k]['title']} - {DATASETS[k]['condition']}")
    spec = DATASETS[ds]
    if need_training(ds):
        st.stop()
    eng = get_engine(ds)
    names = {c: class_info(ds, c)["display"] for c in eng.classes}

    mode = st.radio("Mode", ["Compare two scans", "Single scan"], horizontal=True, label_visibility="collapsed")
    compare_mode = mode == "Compare two scans"

    st.markdown(f"""<div class="patient"><div><small>Patient</small><b>{E(patient['name'] or 'Unnamed')}</b></div>
      <div><small>ID</small><b>{E(patient['pid'] or '-')}</b></div><div><small>Age / Sex</small><b>{patient['age']} / {E(patient['sex'])}</b></div>
      <div><small>Study</small><b>{spec['title']}</b></div><div><small>Model</small><b>{E(eng.model_name)}</b></div>
      <div><small>Date</small><b>{datetime.now():%d %b %Y}</b></div></div>""", unsafe_allow_html=True)

    def scan_slot(tag: str, key: str):
        src = st.radio(tag, ["Upload", "Dataset sample"], horizontal=True, key=f"{key}_src_{ds}", label_visibility="collapsed")
        img, name = None, None
        if src == "Upload":
            f = st.file_uploader(tag, type=["jpg", "jpeg", "png", "webp", "bmp"], key=f"{key}_up_{ds}", label_visibility="collapsed")
            if f:
                img, name = Image.open(f).convert("RGB"), f.name
        else:
            a, b = st.columns([2, 1])
            cls = a.selectbox("Class", eng.classes, format_func=lambda c: names[c], key=f"{key}_cls_{ds}")
            paths = eng.sample_paths(cls)
            n = b.number_input("Sample #", 1, max(len(paths), 1), 1, key=f"{key}_n_{ds}")
            p = paths[int(n) - 1]
            if p.is_file():
                img, name = Image.open(p).convert("RGB"), p.name
            else:
                st.warning(f"Sample file not found: {p}. Keep the dataset in the data/ folder.")
        if img is not None:
            st.image(img, caption=name, use_container_width=True)
        return img, name

    cA, cB = st.columns(2) if compare_mode else (st.container(), None)
    with cA:
        st.markdown("**🩻 Scan A" + (" - current study**" if compare_mode else "**"))
        imgA, nameA = scan_slot("Scan A", "A")
    imgB = nameB = None
    if compare_mode:
        with cB:
            st.markdown("**🩻 Scan B - prior / comparison**")
            imgB, nameB = scan_slot("Scan B", "B")

    ready = imgA is not None and (imgB is not None or not compare_mode)
    if st.button("🔬 Run AI analysis", type="primary", disabled=not ready):
        with st.spinner("Extracting deep features, classifying and matching ..."):
            if compare_mode:
                res = eng.compare(imgA, imgB, threshold)
                scans = [dict(name="Scan A", file=nameA, image=imgA, analysis=res["a"]),
                         dict(name="Scan B", file=nameB, image=imgB, analysis=res["b"])]
            else:
                res = None
                scans = [dict(name="Scan A", file=nameA, image=imgA, analysis=eng.analyse(imgA, threshold))]
            if heat_on:
                for s in scans:
                    s["heat"] = eng.explain(s["image"], s["analysis"], grid=grid_n)
        st.session_state["run"] = dict(ds=ds, scans=scans, res=res, time=datetime.now())
    elif not ready:
        st.info("Add " + ("two scans" if compare_mode else "a scan") + " (upload or pick dataset samples) to enable analysis.")

    run = st.session_state.get("run")
    if run and run["ds"] == ds:
        scans, res = run["scans"], run["res"]
        section("Results")
        cols = st.columns(len(scans))
        for col, s in zip(cols, scans):
            a = s["analysis"]
            fg, bg = SEVERITY[a["severity"]]
            with col:
                tabs = st.tabs(["Scan", "AI attention map"]) if s.get("heat") else [st.container()]
                with tabs[0]:
                    st.image(s["image"], use_container_width=True)
                if s.get("heat"):
                    with tabs[1]:
                        st.image(s["heat"], use_container_width=True, caption="Red / yellow = regions that drove the prediction")
                st.markdown(f'<div class="verdict" style="background:{bg};border-left:8px solid {fg}"><div class="t" style="color:{fg}">{s["name"]} · {E(str(s["file"]))}</div>'
                            f'<div class="m" style="color:{fg}">{E(a["headline"])}</div>'
                            f'<div class="s">Confidence <b>{a["confidence"] * 100:.1f}%</b> · {E(a["note"])}</div></div>', unsafe_allow_html=True)
                if a["out_of_distribution"]:
                    st.warning("This image looks unlike the training scans for this modality - check that the correct modality is selected.")
                pos = spec.get("positive_class")
                if pos in a["probs"]:
                    st.plotly_chart(viz3d.gauge(a["probs"][pos] * 100, f"{names[pos]} probability", fg),
                                    use_container_width=True, key=f"g_{s['name']}")
                st.plotly_chart(viz3d.prob_bars(a["probs"], names, a["label"]), use_container_width=True, key=f"p_{s['name']}")

        if res:
            fgs = "#15803d" if res["similarity"] >= 75 else "#b45309" if res["similarity"] >= 45 else "#b91c1c"
            g, t = st.columns([1, 2])
            with g:
                st.plotly_chart(viz3d.gauge(res["similarity"], "Clinical similarity index", fgs), use_container_width=True, key="g_sim")
            with t:
                st.markdown(f'<div class="simbox"><div class="kpi-l">Image-matching result</div><div class="big">{res["strength"]} · {res["similarity"]}%</div>'
                            f'<p style="margin:6px 0 0 0;color:#334155">{E(res["summary"])}</p></div>', unsafe_allow_html=True)
                m1, m2 = st.columns(2)
                m1.metric("Raw ResNet50 cosine", f'{res["raw_cosine"]:.3f}')
                m2.metric("Latent-space cosine", f'{res["latent_cosine"]:.3f}')

        section("Deep dive")
        tabs = st.tabs(["🧊 3D embedding space", "🏔️ 3D tissue relief", "🗂️ Similar reference cases", "📄 Report"])
        with tabs[0]:
            st.caption("Every dot is a reference scan projected to 3-D (PCA). The black / orange diamonds are your scans - "
                       "the closer to a cluster, the more that diagnosis resembles it. Drag to rotate.")
            q = [dict(name=s["name"], coords=s["analysis"]["coords"], color=c) for s, c in zip(scans, ["#111827", "#f97316"])]
            fig = viz3d.embedding_3d(eng.lib_coords, eng.lib_labels, eng.classes, [names[c] for c in eng.classes], q)
            components.html(viz3d.rotating_html(fig, speed=0.003, radius=1.8), height=540)
        with tabs[1]:
            pick = st.radio("Scan", [s["name"] for s in scans], horizontal=True) if len(scans) > 1 else scans[0]["name"]
            sc = next(s for s in scans if s["name"] == pick)
            st.caption("Pixel intensity rendered as a 3-D surface - bright dense tissue rises, air-filled regions sink.")
            st.plotly_chart(viz3d.tissue_relief(sc["image"]), use_container_width=True, key="relief")
        with tabs[2]:
            for s in scans:
                st.markdown(f"**{s['name']} - closest reference cases**")
                nc = st.columns(len(s["analysis"]["neighbours"]))
                for c, nb in zip(nc, s["analysis"]["neighbours"]):
                    p = eng.resolve(nb["path"])
                    if p.is_file():
                        c.image(Image.open(p), use_container_width=True)
                    c.caption(f"**{nb['display']}** · {nb['similarity'] * 100:.1f}% similar")
        with tabs[3]:
            pdf = build_pdf(patient, spec["title"], scans, res, eng.model_name)
            st.download_button("📄 Download clinical report (PDF)", pdf, file_name=f"MediScan_{ds}_{run['time']:%Y%m%d_%H%M%S}.pdf",
                               mime="application/pdf", type="primary")
            st.caption("The PDF contains patient details, findings with AI attention maps, probabilities and the similarity score.")
        st.markdown('<div class="disclaimer"><b>Decision support only.</b> Not a diagnosis - findings must be confirmed by a qualified clinician.</div>',
                    unsafe_allow_html=True)


# ================================================================ MODEL LAB
elif page == PAGES[2]:
    section("Model lab - supervised-learning evaluation")
    ds = st.selectbox("Modality", list(DATASETS), format_func=lambda k: f"{DATASETS[k]['icon']}  {DATASETS[k]['title']}")
    m = load_metrics(ds)
    if not m:
        need_training(ds)
        st.stop()
    t = m["test"]
    cls_names = [class_info(ds, c)["display"] for c in m["classes"]]
    c = st.columns(5)
    for col, (lab, val) in zip(c, [("Accuracy", t["accuracy"]), ("Precision", t["precision"]), ("Recall", t["recall"]),
                                   ("F1-score", t["f1"]), ("ROC-AUC", t["roc_auc"])]):
        col.markdown(f'<div class="card" style="text-align:center"><div class="kpi">{val * 100:.1f}%</div><div class="kpi-l">{lab} (macro)</div></div>',
                     unsafe_allow_html=True)
    st.caption(f"Best model: **{m['model']}** · features: {m['backend']} · {m['n_images']} images "
               f"({m['n_dev']} train/CV, {m['n_test']} hold-out test) · PCA {m['pca_components']} components · {m['cv_folds']}-fold stratified CV")
    if m["n_test"] < 60:
        st.info(f"The hold-out test set has only {m['n_test']} images, so these numbers are noisy - treat them as indicative, not definitive.")

    a, b = st.columns(2)
    with a:
        section("Classifier benchmark (cross-validation)")
        st.plotly_chart(viz3d.cv_bars(m["cv"], m["model"]), use_container_width=True)
    with b:
        section("Confusion matrix (test set)")
        st.plotly_chart(viz3d.confusion_heatmap(t["confusion_matrix"], cls_names), use_container_width=True)

    a, b = st.columns(2)
    with a:
        if "roc" in t:
            section("ROC curve")
            st.plotly_chart(viz3d.roc_plot(t["roc"]["fpr"], t["roc"]["tpr"], t["roc_auc"]), use_container_width=True)
        else:
            section("Per-class F1")
            rep = t["report"]
            st.bar_chart(pd.Series({class_info(ds, k)["display"]: rep[k]["f1-score"] for k in m["classes"]}))
    with b:
        if m.get("learning_curve"):
            section("Learning curve")
            st.plotly_chart(viz3d.learning_curve_plot(m["learning_curve"]), use_container_width=True)

    a, b = st.columns(2)
    with a:
        section("Hyper-parameter tuning")
        tu = m["tuning"]
        rows = [dict(Strategy="Default", Macro_F1=tu["baseline_f1"], Parameters="-")]
        for k in ("grid", "random"):
            if tu.get(k):
                rows.append(dict(Strategy=k.capitalize() + " search", Macro_F1=tu[k]["best_score"], Parameters=", ".join(f"{p.replace('clf__', '')}={v[:7]}" for p, v in tu[k]["best_params"].items())))
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption(f"Selected: **{tu['winner']}**")
    with b:
        section("Global importance (permutation)")
        st.plotly_chart(viz3d.importance_plot(m["importance"]), use_container_width=True)

    with st.expander("Full CV table & classification report"):
        st.dataframe(pd.DataFrame(m["cv"]), hide_index=True, use_container_width=True)
        st.dataframe(pd.DataFrame(t["report"]).T.round(3), use_container_width=True)


# =============================================================== 3D EXPLORER
elif page == PAGES[3]:
    section("3D embedding explorer")
    ds = st.selectbox("Modality", list(DATASETS), format_func=lambda k: f"{DATASETS[k]['icon']}  {DATASETS[k]['title']}")
    if need_training(ds):
        st.stop()
    eng = get_engine(ds)
    names = [class_info(ds, c)["display"] for c in eng.classes]
    st.caption("Each point is one scan; its position comes from the 2048-dim ResNet50 feature vector reduced to 3 principal components. "
               "Well-separated clusters = the disease is visually learnable.")
    spin = st.toggle("Auto-rotate", value=True)
    fig = viz3d.embedding_3d(eng.lib_coords, eng.lib_labels, eng.classes, names, height=600)
    if spin:
        components.html(viz3d.rotating_html(fig, speed=0.004), height=620)
    else:
        st.plotly_chart(fig, use_container_width=True)


# ============================================================= SYLLABUS MAP
else:
    section("INT395 Supervised Learning - syllabus coverage")
    rows = [
        ("CO1", "Unit I", "Data exploration, class balance, scaling (StandardScaler), dimensionality reduction (PCA), stratified splitting", "train_model.py · features.py"),
        ("CO2", "Unit II", "Logistic Regression, kNN, Decision Tree, SVM, Naive Bayes; accuracy, precision, recall, F1, ROC-AUC, confusion matrix", "train_model.py · Model Lab"),
        ("CO3", "Unit III", "Random Forest, Gradient Boosting, Stacking; Grid & Randomized search; permutation importance + occlusion (LIME-style) maps", "train_model.py · image_match.py"),
        ("CO6", "Unit VI", "scikit-learn Pipeline, Stratified K-fold CV, learning curves, joblib serialisation, Streamlit deployment", "train_model.py · app.py"),
        ("Lab 6", "Practical", "Disease-diagnosis prediction with multiple classification measures", "Diagnosis Workstation"),
        ("Lab 13-14", "Practical", "Deploy model as Streamlit app; end-to-end decision-support system with explainability", "app.py · report.py"),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Outcome", "Unit", "What this project does", "Where"]), hide_index=True, use_container_width=True)
    st.markdown("**Pipeline**")
    st.code("scan -> ResNet50 (final layer removed) -> 2048-d vector\n"
            "     -> StandardScaler -> PCA(<=40)\n"
            "     -> best of {LogReg, kNN, Tree, SVM, NB, RF, GB, Stacking}  (CV + tuning)\n"
            "     -> class probabilities  +  cosine similarity between two scans", language="text")
    st.latex(r"\text{similarity}=\cos(\theta)=\frac{A\cdot B}{\|A\|\,\|B\|}")
