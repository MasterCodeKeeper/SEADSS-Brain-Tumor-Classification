"""
app.py — Brain Tumor ML Results Dashboard
Owner: Tyrae McDuffie

HOW TO RUN (from the project root folder):
    streamlit run dashboard/app.py

Then open the URL it prints (usually http://localhost:8501) in your browser.

WHAT THIS DOES:
    Reads result files that teammates saved to the docs/ folder and displays
    them as interactive charts and tables. If a file isn't ready yet, the page
    shows a placeholder message instead of crashing.

INPUT FILES (all written by teammates — this app only reads, never writes):
    docs/class_distribution.png    ← Milad (notebook 01)
    docs/exp1_arch_comparison.csv  ← Kevin (notebook 03)
    docs/exp2_per_class.csv        ← Kevin (notebook 03)
    docs/exp3_focal_loss.csv       ← Kevin (notebook 03)
    docs/exp4_augmentation.csv     ← Kevin (notebook 03)
    docs/exp5_frozen_vs_finetuned.csv ← Kevin (notebook 03)
    docs/gradcam_grid.png          ← Hameedreza (notebook 04)
    docs/uncertainty_scores.csv    ← Sebastian (notebook 05)
"""

# ── Imports ───────────────────────────────────────────────────────────────────
# streamlit    → the dashboard framework (like PowerPoint but in Python)
# pandas       → reads CSV files into tables
# matplotlib   → makes charts
# pathlib      → handles file paths cleanly across Mac/Windows/Linux
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
# Path(__file__) = this file (app.py)
# .parent       = the dashboard/ folder
# .parent.parent = the project root
# / 'docs'      = the docs/ folder inside the project root
DOCS = Path(__file__).parent.parent / 'docs'

# ── Page configuration ────────────────────────────────────────────────────────
# st.set_page_config must be the FIRST streamlit call — sets the browser tab title
# layout='wide' uses the full browser width instead of a narrow center column
st.set_page_config(
    page_title="Brain Tumor ML Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Helper: check if a file exists and show a warning if not ──────────────────
def file_status(path: Path, label: str, owner: str, notebook: str) -> bool:
    """
    Returns True if the file exists.
    If it doesn't, shows a yellow warning box explaining who provides it.
    """
    if path.exists():
        return True
    # st.warning shows a yellow box — good for "not ready yet" messages
    st.warning(
        f"**{label}** not found.\n\n"
        f"- **Who provides it:** {owner}\n"
        f"- **How:** Run `{notebook}` and it will be saved automatically.\n"
        f"- **Where it should land:** `docs/{path.name}`"
    )
    return False


# ── Sidebar navigation ────────────────────────────────────────────────────────
# st.sidebar puts widgets in the left panel
# st.sidebar.radio gives radio buttons — only one page selected at a time
st.sidebar.title("Brain Tumor ML")
st.sidebar.markdown("**CSC 7333 — Group 3 | LSU Spring 2026**")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate to:",
    [
        "1 · Dataset Overview",
        "2 · Model Comparison",
        "3 · Experiment Results",
        "4 · Explainability (Grad-CAM)",
        "5 · Uncertainty Analysis",
    ]
)

# Show a file readiness summary in the sidebar so you can see at a glance
# which teammates have finished their notebooks
st.sidebar.markdown("---")
st.sidebar.markdown("**File Readiness**")

files_to_check = {
    "class_distribution.png": "Milad",
    "exp1_arch_comparison.csv": "Kevin",
    "exp2_per_class.csv": "Kevin",
    "exp3_focal_loss.csv": "Kevin",
    "exp4_augmentation.csv": "Kevin",
    "exp5_frozen_vs_finetuned.csv": "Kevin",
    "gradcam_grid.png": "Hameedreza",
    "uncertainty_scores.csv": "Sebastian",
}

for fname, owner in files_to_check.items():
    exists = (DOCS / fname).exists()
    # Use green check or red X emoji to show status at a glance
    icon = "✅" if exists else "❌"
    st.sidebar.markdown(f"{icon} `{fname}` ({owner})")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Dataset Overview
# ═════════════════════════════════════════════════════════════════════════════

if page == "1 · Dataset Overview":
    # st.title makes a large heading
    st.title("Dataset Overview")
    st.markdown(
        "Brain MRI images across **15 classes** — 14 tumor types plus a Normal class. "
        "Source: Kaggle Brain Tumor MRI Dataset (shared via Microsoft Teams by Chidera)."
    )

    dist_path = DOCS / 'class_distribution.png'

    if file_status(dist_path, "class_distribution.png", "Milad", "01_data_pipeline_milad.ipynb"):
        # st.image shows a PNG/JPG file — use_container_width stretches it to fill the space
        st.image(str(dist_path), caption="Image count per tumor class", use_container_width=True)

        # If we also have the per-class CSV, show summary stats
        per_class_path = DOCS / 'exp2_per_class.csv'
        if per_class_path.exists():
            df = pd.read_csv(per_class_path)

            # st.columns splits the page into side-by-side sections
            col1, col2, col3 = st.columns(3)

            if 'Support' in df.columns:
                total = df['Support'].sum()
                most_common = df.loc[df['Support'].idxmax(), 'Class'] if 'Class' in df.columns else "—"
                rarest = df.loc[df['Support'].idxmin(), 'Class'] if 'Class' in df.columns else "—"
                imbalance = round(df['Support'].max() / df['Support'].min(), 1) if df['Support'].min() > 0 else "—"

                # st.metric shows a big number with a label — great for key stats
                col1.metric("Total Test Images", f"{int(total):,}")
                col2.metric("Most Common Class", most_common)
                col3.metric("Imbalance Ratio (max/min)", f"{imbalance}x")
    else:
        # Show placeholder content so the page isn't empty
        st.info(
            "Once Milad runs notebook 01, the class distribution chart will appear here.\n\n"
            "**Expected:** A bar chart with 15 bars, one per tumor class, showing image counts."
        )


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Model Comparison
# ═════════════════════════════════════════════════════════════════════════════

elif page == "2 · Model Comparison":
    st.title("Model Comparison: EfficientNet-B3 vs ResNet50")
    st.markdown("**Experiment 1** — Which architecture performs better on brain tumor classification?")

    exp1_path = DOCS / 'exp1_arch_comparison.csv'
    exp2_path = DOCS / 'exp2_per_class.csv'

    if file_status(exp1_path, "exp1_arch_comparison.csv", "Kevin", "03_evaluation_kevin.ipynb"):
        df = pd.read_csv(exp1_path)

        # Show the raw table — st.dataframe makes it scrollable and sortable
        st.subheader("Summary Metrics")
        st.dataframe(df, use_container_width=True)

        # If the CSV has F1 columns for both models, plot a side-by-side bar chart
        eff_col = next((c for c in df.columns if 'efficientnet' in c.lower() or 'eff' in c.lower()), None)
        res_col = next((c for c in df.columns if 'resnet' in c.lower() or 'res' in c.lower()), None)
        class_col = next((c for c in df.columns if 'class' in c.lower()), None)

        if eff_col and res_col and class_col:
            st.subheader("F1 Score by Class")
            # matplotlib figure — we create it then pass to st.pyplot()
            fig, ax = plt.subplots(figsize=(12, 5))
            x = range(len(df))
            width = 0.35
            ax.bar([xi - width/2 for xi in x], df[eff_col], width, label='EfficientNet-B3', color='steelblue', alpha=0.85)
            ax.bar([xi + width/2 for xi in x], df[res_col], width, label='ResNet50', color='tomato', alpha=0.85)
            ax.set_xticks(list(x))
            ax.set_xticklabels(df[class_col], rotation=45, ha='right', fontsize=8)
            ax.set_ylim(0, 1.05)
            ax.set_ylabel('F1 Score')
            ax.set_title('EfficientNet-B3 vs ResNet50 — Per-Class F1')
            ax.legend()
            plt.tight_layout()
            # st.pyplot renders a matplotlib figure in the dashboard
            st.pyplot(fig)
            plt.close(fig)  # close figure to free memory
    else:
        st.info(
            "Once Kevin runs notebook 03 (Experiment 1), the model comparison charts will appear here.\n\n"
            "**Expected:** Side-by-side F1 bars for EfficientNet-B3 and ResNet50 across all 15 classes."
        )

    st.markdown("---")

    if file_status(exp2_path, "exp2_per_class.csv", "Kevin", "03_evaluation_kevin.ipynb"):
        df2 = pd.read_csv(exp2_path)
        st.subheader("Per-Class Performance (Best Model)")

        # Highlight worst-performing classes — sort by F1 ascending
        if 'F1' in df2.columns:
            df2_sorted = df2.sort_values('F1')
            st.markdown("**Classes sorted by F1 (worst first)** — these are the hardest tumor types to classify:")
            st.dataframe(df2_sorted, use_container_width=True)

            # Color-coded bar chart — red for low F1, green for high
            fig2, ax2 = plt.subplots(figsize=(10, 4))
            colors = ['#d73027' if f < 0.7 else '#fee08b' if f < 0.85 else '#1a9850' for f in df2_sorted['F1']]
            ax2.barh(df2_sorted['Class'] if 'Class' in df2_sorted.columns else range(len(df2_sorted)),
                     df2_sorted['F1'], color=colors)
            ax2.set_xlim(0, 1.05)
            ax2.set_xlabel('F1 Score')
            ax2.set_title('Per-Class F1 — Red = needs attention, Green = performing well')
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Experiment Results
# ═════════════════════════════════════════════════════════════════════════════

elif page == "3 · Experiment Results":
    st.title("Experiment Results")
    st.markdown(
        "Experiments 3, 4, and 5 — each one changes a single variable to measure its impact. "
        "All provided by Kevin (notebook 03)."
    )

    # ── Experiment 3: Focal Loss ──────────────────────────────────────────────
    st.subheader("Experiment 3 — Focal Loss vs Cross-Entropy")
    st.markdown("Does switching the loss function help the model handle class imbalance?")

    exp3_path = DOCS / 'exp3_focal_loss.csv'
    if file_status(exp3_path, "exp3_focal_loss.csv", "Kevin", "03_evaluation_kevin.ipynb"):
        df3 = pd.read_csv(exp3_path)
        st.dataframe(df3, use_container_width=True)

        # If we have F1 columns for both conditions, plot comparison
        base_col = next((c for c in df3.columns if 'cross' in c.lower() or 'base' in c.lower() or 'ce' in c.lower()), None)
        focal_col = next((c for c in df3.columns if 'focal' in c.lower()), None)
        if base_col and focal_col:
            fig3, ax3 = plt.subplots(figsize=(10, 4))
            x = range(len(df3))
            ax3.plot(list(x), df3[base_col], 'o-', label='Cross-Entropy', color='steelblue')
            ax3.plot(list(x), df3[focal_col], 's-', label='Focal Loss', color='darkorange')
            ax3.set_ylim(0, 1.05)
            ax3.set_ylabel('F1 Score')
            ax3.set_title('Focal Loss vs Cross-Entropy — Per-Class F1')
            ax3.legend()
            plt.tight_layout()
            st.pyplot(fig3)
            plt.close(fig3)
    else:
        st.info("Waiting for Kevin's Experiment 3 results.")

    st.markdown("---")

    # ── Experiment 4: Augmentation ────────────────────────────────────────────
    st.subheader("Experiment 4 — With vs Without Data Augmentation")
    st.markdown("How much does Albumentations augmentation improve generalization?")

    exp4_path = DOCS / 'exp4_augmentation.csv'
    if file_status(exp4_path, "exp4_augmentation.csv", "Kevin", "03_evaluation_kevin.ipynb"):
        df4 = pd.read_csv(exp4_path)
        st.dataframe(df4, use_container_width=True)

        aug_col  = next((c for c in df4.columns if 'aug' in c.lower()), None)
        noaug_col = next((c for c in df4.columns if 'no' in c.lower() and 'aug' in c.lower()), None)
        if aug_col and noaug_col:
            fig4, ax4 = plt.subplots(figsize=(10, 4))
            x = range(len(df4))
            ax4.plot(list(x), df4[aug_col],   'o-', label='With Augmentation', color='steelblue')
            ax4.plot(list(x), df4[noaug_col], 's-', label='No Augmentation', color='tomato')
            ax4.set_ylim(0, 1.05)
            ax4.set_ylabel('F1 Score')
            ax4.set_title('Augmentation Impact — Per-Class F1')
            ax4.legend()
            plt.tight_layout()
            st.pyplot(fig4)
            plt.close(fig4)
    else:
        st.info("Waiting for Kevin's Experiment 4 results.")

    st.markdown("---")

    # ── Experiment 5: Frozen vs Fine-Tuned ───────────────────────────────────
    st.subheader("Experiment 5 — Frozen Backbone vs Full Fine-Tuning")
    st.markdown("Does unfreezing the backbone layers improve accuracy beyond the head-only baseline?")

    exp5_path = DOCS / 'exp5_frozen_vs_finetuned.csv'
    if file_status(exp5_path, "exp5_frozen_vs_finetuned.csv", "Kevin", "03_evaluation_kevin.ipynb"):
        df5 = pd.read_csv(exp5_path)
        st.dataframe(df5, use_container_width=True)

        frozen_col = next((c for c in df5.columns if 'frozen' in c.lower()), None)
        tuned_col  = next((c for c in df5.columns if 'fine' in c.lower() or 'tuned' in c.lower() or 'best' in c.lower()), None)
        if frozen_col and tuned_col:
            fig5, ax5 = plt.subplots(figsize=(10, 4))
            x = range(len(df5))
            ax5.plot(list(x), df5[frozen_col], 's-', label='Frozen Backbone', color='gray')
            ax5.plot(list(x), df5[tuned_col],  'o-', label='Fine-Tuned (Stage 2)', color='steelblue')
            ax5.set_ylim(0, 1.05)
            ax5.set_ylabel('F1 Score')
            ax5.set_title('Frozen vs Fine-Tuned — Per-Class F1')
            ax5.legend()
            plt.tight_layout()
            st.pyplot(fig5)
            plt.close(fig5)
    else:
        st.info("Waiting for Kevin's Experiment 5 results.")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Explainability (Grad-CAM)
# ═════════════════════════════════════════════════════════════════════════════

elif page == "4 · Explainability (Grad-CAM)":
    st.title("Explainability — Grad-CAM Heatmaps")
    st.markdown(
        "Grad-CAM (Gradient-weighted Class Activation Mapping) shows **where in the image** "
        "the model looks when making a prediction. This is critical for medical AI — a model "
        "that looks at the right region is more trustworthy than one that gets the right answer "
        "for the wrong reason."
    )

    gradcam_path = DOCS / 'gradcam_grid.png'

    if file_status(gradcam_path, "gradcam_grid.png", "Hameedreza", "04_gradcam.ipynb"):
        st.image(str(gradcam_path), caption="Grad-CAM heatmaps — one row per tumor class. "
                 "Hot (red/yellow) regions = where the model focused its attention.",
                 use_container_width=True)

        st.markdown("---")
        st.markdown(
            "**How to read these:** Each row shows a sample image for one tumor class. "
            "The left column is the original MRI. The right column overlays the Grad-CAM heatmap. "
            "Red = high attention, blue = low attention. "
            "Ideally the hot region aligns with the actual tumor location."
        )
    else:
        st.info(
            "Once Hameedreza runs notebook 04, the Grad-CAM grid will appear here.\n\n"
            "**Expected:** A grid of MRI images with heatmap overlays — one row per tumor class, "
            "showing which parts of the image the model focuses on."
        )


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 5 — Uncertainty Analysis
# ═════════════════════════════════════════════════════════════════════════════

elif page == "5 · Uncertainty Analysis":
    st.title("Uncertainty Analysis — Monte Carlo Dropout")
    st.markdown(
        "MC Dropout runs each test image through the model **30 times** with random neurons "
        "dropped each pass. The spread of those 30 predictions tells us how *uncertain* the "
        "model is — high spread = uncertain, even if the final answer is confident. "
        "This is **Experiment 6** (Kevin)."
    )

    unc_path = DOCS / 'uncertainty_scores.csv'

    if file_status(unc_path, "uncertainty_scores.csv", "Sebastian", "05_mc_dropout.ipynb"):
        df_unc = pd.read_csv(unc_path)

        # Show basic stats
        st.subheader("Summary")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Test Images", f"{len(df_unc):,}")

        if 'is_correct' in df_unc.columns:
            accuracy = df_unc['is_correct'].mean()
            col2.metric("Overall Accuracy", f"{accuracy:.1%}")

        if 'entropy' in df_unc.columns:
            mean_entropy = df_unc['entropy'].mean()
            col3.metric("Mean Entropy (avg uncertainty)", f"{mean_entropy:.4f}")

        st.markdown("---")

        # ── Chart 1: Entropy histogram — correct vs wrong predictions ─────────
        st.subheader("Entropy Distribution: Correct vs Incorrect Predictions")
        st.markdown(
            "If uncertainty is meaningful, wrong predictions should have higher entropy "
            "(more spread across the 30 MC passes) than correct ones."
        )

        if 'entropy' in df_unc.columns and 'is_correct' in df_unc.columns:
            fig_hist, ax_hist = plt.subplots(figsize=(10, 4))
            # Plot two overlapping histograms — one for correct, one for wrong
            correct   = df_unc[df_unc['is_correct'] == True]['entropy']
            incorrect = df_unc[df_unc['is_correct'] == False]['entropy']
            ax_hist.hist(correct,   bins=40, alpha=0.6, label=f'Correct ({len(correct):,})',   color='steelblue')
            ax_hist.hist(incorrect, bins=40, alpha=0.6, label=f'Incorrect ({len(incorrect):,})', color='tomato')
            ax_hist.set_xlabel('Entropy (higher = more uncertain)')
            ax_hist.set_ylabel('Number of Images')
            ax_hist.set_title('Uncertainty Distribution — Correct vs Incorrect Predictions')
            ax_hist.legend()
            plt.tight_layout()
            st.pyplot(fig_hist)
            plt.close(fig_hist)
        else:
            st.warning("CSV is missing 'entropy' or 'is_correct' columns — check Sebastian's notebook output.")

        st.markdown("---")

        # ── Chart 2: Accuracy by uncertainty bucket ───────────────────────────
        st.subheader("Accuracy by Uncertainty Bucket")
        st.markdown(
            "Split images into low / medium / high uncertainty groups. "
            "If the uncertainty score is useful, accuracy should drop as uncertainty rises."
        )

        if 'entropy' in df_unc.columns and 'is_correct' in df_unc.columns:
            # Cut entropy into 4 equal-width buckets
            df_unc['bucket'] = pd.cut(df_unc['entropy'], bins=4,
                                      labels=['Low', 'Medium-Low', 'Medium-High', 'High'])
            bucket_acc = df_unc.groupby('bucket', observed=True)['is_correct'].mean().reset_index()
            bucket_acc.columns = ['Uncertainty Bucket', 'Accuracy']

            fig_bkt, ax_bkt = plt.subplots(figsize=(7, 4))
            colors_bkt = ['#1a9850', '#fee08b', '#f46d43', '#d73027']
            ax_bkt.bar(bucket_acc['Uncertainty Bucket'], bucket_acc['Accuracy'],
                       color=colors_bkt[:len(bucket_acc)], alpha=0.85)
            ax_bkt.set_ylim(0, 1.05)
            ax_bkt.set_ylabel('Accuracy')
            ax_bkt.set_title('Accuracy Drops as Uncertainty Rises')
            for i, row in bucket_acc.iterrows():
                ax_bkt.text(i, row['Accuracy'] + 0.01, f"{row['Accuracy']:.1%}",
                            ha='center', fontsize=10)
            plt.tight_layout()
            st.pyplot(fig_bkt)
            plt.close(fig_bkt)

        st.markdown("---")

        # ── Chart 3: Per-class mean uncertainty ──────────────────────────────
        st.subheader("Per-Class Mean Uncertainty")
        st.markdown("Which tumor types is the model most uncertain about?")

        if 'entropy' in df_unc.columns and 'true_label' in df_unc.columns:
            class_unc = df_unc.groupby('true_label')['entropy'].mean().reset_index()
            class_unc.columns = ['Class', 'Mean Entropy']
            class_unc = class_unc.sort_values('Mean Entropy', ascending=False)

            fig_cls, ax_cls = plt.subplots(figsize=(10, 4))
            ax_cls.barh(class_unc['Class'], class_unc['Mean Entropy'],
                        color='steelblue', alpha=0.85)
            ax_cls.set_xlabel('Mean Entropy (higher = less confident)')
            ax_cls.set_title('Per-Class Uncertainty — Which Tumors Confuse the Model Most?')
            plt.tight_layout()
            st.pyplot(fig_cls)
            plt.close(fig_cls)

        # Show the raw table at the bottom — always useful for the report
        st.markdown("---")
        st.subheader("Raw Data (first 50 rows)")
        st.dataframe(df_unc.head(50), use_container_width=True)

    else:
        st.info(
            "Once Sebastian runs notebook 05, the uncertainty analysis will appear here.\n\n"
            "**Expected:** Entropy histogram, accuracy-by-uncertainty bucket chart, "
            "and per-class uncertainty rankings."
        )
