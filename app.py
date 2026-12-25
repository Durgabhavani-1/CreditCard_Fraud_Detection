"""FraudShield interactive Streamlit dashboard."""
import pandas as pd
import streamlit as st
from fraudshield.demo import make_demo, demo_examples
from fraudshield.predict import load_bundle, predict
from fraudshield.schema import FEATURES, MAX_BATCH, read_csv
from fraudshield.training import DEFAULT_ARTIFACT, train

st.set_page_config(page_title="FraudShield | Transaction Screening", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.block-container {max-width: 1240px; padding-top: 2.2rem;}
[data-testid="stMetric"] {background: white; border: 1px solid #dce5ee;
border-radius: 12px; padding: 16px 18px; }
[data-testid="stSidebar"] {border-right: 1px solid #dce5ee;}
.hero {background: #132b42; border-radius: 16px; padding: 24px 30px;
color: #fff; margin-bottom: 20px;}
.hero h1 {font-size: 2rem; color: #fff; padding: 0; margin: 0 0 5px;}
.hero p {color: #c8e1e7; margin: 0;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Preparing synthetic demonstration model…")
def demo_bundle():
    return train(make_demo())

@st.cache_resource
def saved_bundle(path, modified):
    return load_bundle(path)

with st.sidebar:
    st.title("FraudShield")
    st.caption("Transaction screening workspace")
    page = st.radio("Navigation", ["Overview", "Single transaction", "Batch screening",
                                  "Model evaluation", "About"], label_visibility="collapsed")
    st.divider()
    if DEFAULT_ARTIFACT.exists():
        modes = ["Saved local model", "Synthetic demo"]
    else:
        modes = ["Synthetic demo"]
    mode = st.radio("Model source", modes)
    st.caption("No card numbers or personal identifiers required.")

try:
    bundle = (saved_bundle(str(DEFAULT_ARTIFACT), DEFAULT_ARTIFACT.stat().st_mtime_ns)
              if mode == "Saved local model" else demo_bundle())
except Exception:
    st.error("Could not load the local model. Retrain with train.py or choose Synthetic demo.")
    st.stop()
report = bundle["report"]
demo = report["source"] == "synthetic_demo"
default_threshold = float(report["threshold"])
with st.sidebar:
    st.divider()
    st.markdown("**Decision threshold**")
    threshold = st.number_input("Flag transactions at or above this score", min_value=0.0,
        max_value=1.0, value=default_threshold, step=.01, format="%.10f",
        key=f"threshold_{mode}_{default_threshold}")
    st.caption(f"Validation-selected threshold: {default_threshold:.4f}")
    st.caption("Changing the threshold does not change the saved evaluation results.")

st.markdown('<div class="hero"><h1>FraudShield</h1><p>Screen transactions, examine model performance and prioritize review.</p></div>',
            unsafe_allow_html=True)
if demo:
    st.warning("SYNTHETIC DEMO · Artificial data only. Results do not measure real-world fraud detection.")
else:
    st.info("LOCAL TRAINED MODEL · Scores are model estimates, not verified fraud or calibrated probabilities.")

def metric_row(test):
    cols = st.columns(4)
    for col, key, label in zip(cols, ["precision","recall","f1","average_precision"],
                                      ["Precision","Recall","F1 score","Average precision"]):
        col.metric(label, f"{test[key]:.2%}")

def show_single(result):
    row = result.iloc[0]
    a,b,c = st.columns(3)
    a.metric("Screening decision", row.decision)
    b.metric("Fraud score", f"{row.fraud_score:.2%}")
    c.metric("Threshold", f"{row.threshold:.2%}")
    st.progress(float(row.fraud_score))
    if row.prediction:
        st.warning("Flagged for review. Investigate before taking action.")
    else:
        st.success("Not flagged at this threshold. This is not proof of legitimacy.")

if page == "Overview":
    st.subheader("Model at a glance")
    a,b,c = st.columns(3)
    a.metric("Selected model", report["model"])
    b.metric("Training records", f"{report['splits']['train']['rows']:,}")
    c.metric("Holdout records", f"{report['splits']['test']['rows']:,}")
    metric_row(report["test"])
    st.subheader("Dataset composition")
    counts = report["quality"]["class_counts"]
    st.bar_chart(pd.DataFrame({"Transactions":[counts["0"],counts["1"]]},
                              index=["Legitimate","Fraud"]))
    st.caption("Counts after dropping unlabelled rows and exact duplicates.")
    st.subheader("Screening workflow")
    st.markdown("**Single transaction** — enter the 29 numerical features.  "
                "\n**Batch screening** — upload a compatible CSV and download scored rows.  "
                "\n**Model evaluation** — inspect validation comparison, holdout metrics and curves.")
elif page == "Single transaction":
    st.subheader("Screen one transaction")
    st.caption("Use the original dataset's V1–V28 transformed values and Amount, not raw card details.")
    choice = st.selectbox("Input starting point", ["Manual entry", "Synthetic example A", "Synthetic example B"])
    if choice != "Manual entry" and not demo:
        st.info("Synthetic examples are intended only for the synthetic model. Use compatible real features here.")
    defaults = dict.fromkeys(FEATURES,0.0)
    if choice != "Manual entry":
        defaults = demo_examples().iloc[0 if choice.endswith("A") else 4].to_dict()
    with st.form("single"):
        amount = st.number_input("Transaction amount (dataset units)", min_value=0.0,
                                 value=float(defaults["Amount"]), format="%.6f", key=f"{choice}_amount")
        with st.expander("Transformed features V1–V28", expanded=True):
            cols = st.columns(4)
            values = {}
            for i, feature in enumerate(FEATURES[:-1]):
                values[feature] = cols[i%4].number_input(feature, value=float(defaults[feature]),
                    format="%.8f", key=f"{choice}_{feature}")
        submitted = st.form_submit_button("Screen transaction", type="primary")
    if submitted:
        try:
            result = predict(bundle,pd.DataFrame([{**values,"Amount":amount}]),threshold)
            show_single(result)
        except ValueError as exc:
            st.error(str(exc))
elif page == "Batch screening":
    st.subheader("Screen a batch of transactions")
    st.caption(f"CSV with V1–V28 and Amount. Optional id and Class are ignored. Maximum {MAX_BATCH:,} rows.")
    c1,c2 = st.columns(2)
    c1.download_button("Download CSV template",pd.DataFrame(columns=FEATURES).to_csv(index=False),
                       "prediction_template.csv","text/csv")
    c2.download_button("Download synthetic sample",demo_examples().to_csv(index=False),
                       "demo_transactions.csv","text/csv")
    source = st.radio("Data source",["Upload CSV","Synthetic example batch"],horizontal=True)
    uploaded = st.file_uploader("Select CSV file",type=["csv"]) if source == "Upload CSV" else None
    st.caption("Use only authorized, anonymized features. Uploaded data is processed in memory, not added to training.")
    if source == "Synthetic example batch" and not demo:
        st.warning("Choose the synthetic model to screen synthetic examples.")
    elif (uploaded is not None or source == "Synthetic example batch") and st.button("Screen batch",type="primary"):
        try:
            frame = read_csv(uploaded,MAX_BATCH) if uploaded is not None else demo_examples()
            st.session_state["batch_result"] = predict(bundle,frame,threshold)
            st.session_state["batch_context"] = (mode,report["created_at"],threshold,source,
                uploaded.file_id if uploaded is not None else None)
        except (ValueError,UnicodeError,pd.errors.ParserError) as exc:
            st.session_state.pop("batch_result",None)
            st.error(str(exc))
    context = (mode,report["created_at"],threshold,source,uploaded.file_id if uploaded is not None else None)
    if "batch_result" in st.session_state and st.session_state.get("batch_context") == context:
        result = st.session_state["batch_result"]
        flagged = int(result.prediction.sum())
        a,b,c = st.columns(3)
        a.metric("Screened",len(result))
        b.metric("Flagged",flagged)
        c.metric("Flagged rate",f"{flagged/len(result):.1%}")
        st.bar_chart(pd.DataFrame({"Transactions":[len(result)-flagged,flagged]},
                                  index=["Not flagged","Review required"]))
        st.dataframe(result,hide_index=True,width="stretch")
        st.download_button("Download screening report",result.to_csv(index=False),
                           "fraudshield_results.csv","text/csv",type="primary")
elif page == "Model evaluation":
    st.subheader("Validation comparison")
    st.caption("Model chosen by validation average precision (AP); thresholds maximize validation F1.")
    compare = pd.DataFrame(report["validation"]).T
    keys = ["average_precision","f1","precision","recall","roc_auc","accuracy","training_rows"]
    st.dataframe(compare[keys].astype(float),width="stretch")
    st.bar_chart(compare[["average_precision","f1"]].astype(float))
    st.subheader("Final holdout evaluation")
    st.caption(f"Locked model: {report['model']} · locked threshold: {default_threshold:.6f}. "
               "Test data was excluded from training and model selection.")
    metric_row(report["test"])
    a,b = st.columns(2)
    a.metric("Accuracy",f"{report['test']['accuracy']:.2%}")
    b.metric("ROC AUC",f"{report['test']['roc_auc']:.4f}")
    cm = pd.DataFrame(report["test"]["confusion_matrix"],index=["Actual legitimate","Actual fraud"],
                      columns=["Predicted legitimate","Predicted fraud"])
    st.markdown("**Confusion matrix**")
    st.dataframe(cm,width="stretch")
    c1,c2 = st.columns(2)
    for col,key,title,x,y in [(c1,"roc","ROC curve","False positive rate","True positive rate"),
        (c2,"pr","Precision–recall curve","Recall","Precision")]:
        with col:
            st.markdown(f"**{title}**")
            curve = report["curves"][key]
            st.line_chart(pd.DataFrame({x:curve["x"],y:curve["y"]}),x=x,y=y)
    st.markdown("**Partition counts**")
    st.dataframe(pd.DataFrame(report["splits"]).T,width="stretch")
else:
    st.subheader("About FraudShield")
    st.markdown("""
**Gopidesi Durga Bhavani** · Credit Card Fraud Detection portfolio project

Three supervised classifiers: Logistic Regression, Support Vector Machine and Random Forest.
Scaled estimators fit their preprocessing inside a pipeline, on training rows only.
The system excludes transaction IDs, selects the model on validation average precision,
tunes a decision threshold using validation F1, and evaluates once on a held-out test set.

**Limitations:** V1–V28 are precomputed features; the original transformation is not supplied.
A score is not a calibrated fraud probability, nor is a flag proof of fraud.
Random partitions do not establish future-time or cross-institution performance.
The demonstration is not a production banking decision system.
""")
    st.markdown("[Original GitHub repository](https://github.com/Durgabhavani-1/CreditCard_Fraud_Detection)")
