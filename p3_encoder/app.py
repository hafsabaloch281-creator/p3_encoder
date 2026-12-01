import math
import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

st.set_page_config(page_title="Student Counselling Emotion & Attention Inspector", layout="wide")
st.title("Student Counselling Emotion Classifier & Attention Inspector")
st.caption("Model loaded from Hugging Face Hub: `Ahm-d18/distilbert-emotion`")

MODEL_ID = "Ahm-d18/distilbert-emotion"

FALLBACK_ID2LABEL = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise",
}


@st.cache_resource
def load_model_and_tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    mdl = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        output_attentions=True,
        attn_implementation="eager",
    )
    mdl.eval()
    return tok, mdl


with st.spinner("Loading fine-tuned DistilBERT model and tokenizer..."):
    tokenizer, model = load_model_and_tokenizer()

raw_id2label = getattr(model.config, "id2label", None) or FALLBACK_ID2LABEL
id2label = {int(k): v for k, v in raw_id2label.items()}
num_classes = len(id2label)
num_layers = model.config.num_hidden_layers  # 6 layers in DistilBERT

# Shared user input box across tabs (or updated directly by the user)
user_message = st.text_area(
    "Enter a student message to analyze:",
    value="",
    placeholder="Type or paste a student message here (e.g., 'I feel completely overwhelmed before tomorrow's exam')...",
    height=110,
)

tab1, tab2 = st.tabs(["Tab 1: Classifier", "Tab 2: Attention"])

# ---------------------------------------------------------
# TAB 1: Emotion Classification & Probability Bar Chart
# ---------------------------------------------------------
with tab1:
    st.subheader("Predicted Emotion & Class Probabilities")
    if not user_message.strip():
        st.info("Enter a message in the box above to see the predicted emotion and probabilities.")
    else:
        inputs = tokenizer(
            user_message.strip(),
            return_tensors="pt",
            truncation=True,
            max_length=128,
        )
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().numpy()

        pred_idx = int(np.argmax(probs))
        pred_emotion = id2label.get(pred_idx, str(pred_idx))
        confidence = float(probs[pred_idx])

        c1, c2 = st.columns(2)
        c1.metric("Predicted Emotion", pred_emotion.upper())
        c2.metric("Confidence Score", f"{confidence:.4f} ({confidence * 100:.2f}%)")

        prob_df = pd.DataFrame([
            {
                "Emotion": id2label.get(i, f"Class {i}"),
                "Probability": round(float(probs[i]), 4),
            }
            for i in range(num_classes)
        ])

        chart = (
            alt.Chart(prob_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Emotion:N", sort=None),
                y=alt.Y("Probability:Q", scale=alt.Scale(domain=[0, 1]), title="Probability"),
                color=alt.Color("Emotion:N", legend=None),
                tooltip=["Emotion", "Probability"],
            )
            .properties(height=340)
        )
        labels = chart.mark_text(dy=-8, fontWeight="bold").encode(text="Probability:Q")
        st.altair_chart(chart + labels, use_container_width=True)
        st.dataframe(prob_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# TAB 2: Layer Slider & Multi-Head Attention Heatmaps
# ---------------------------------------------------------
with tab2:
    st.subheader("Self-Attention Heatmaps Across All Heads")
    if not user_message.strip():
        st.info("Enter a message in the box above to inspect token-to-token attention heads.")
    else:
        selected_layer = st.slider(
            "Select Transformer Encoder Layer",
            min_value=1,
            max_value=num_layers,
            value=1,
            step=1,
        )

        inputs = tokenizer(
            user_message.strip(),
            return_tensors="pt",
            truncation=True,
            max_length=128,
        )
        input_ids = inputs["input_ids"][0].cpu().tolist()
        tokens = tokenizer.convert_ids_to_tokens(input_ids)

        with torch.no_grad():
            outputs = model(**inputs)

        # outputs.attentions is a tuple of (num_layers,) tensors, each shape: (batch, num_heads, seq_len, seq_len)
        layer_attn = outputs.attentions[selected_layer - 1][0].cpu().numpy()
        num_heads = layer_attn.shape[0]
        seq_len = len(tokens)

        st.write(f"**Layer {selected_layer}** — **{num_heads} Attention Heads** ({seq_len} tokens)")

        cols_per_row = 3
        num_rows = math.ceil(num_heads / cols_per_row)
        fig_width = max(14, seq_len * 0.7 * cols_per_row)
        fig_height = max(8, seq_len * 0.65 * num_rows)

        fig, axes = plt.subplots(num_rows, cols_per_row, figsize=(fig_width, fig_height))
        axes_flat = np.array(axes).reshape(-1)

        for h in range(num_heads):
            ax = axes_flat[h]
            im = ax.imshow(layer_attn[h], cmap="viridis", vmin=0.0, vmax=max(float(layer_attn[h].max()), 1e-6))
            ax.set_title(f"Head {h + 1}", fontsize=11, fontweight="bold")
            ax.set_xticks(range(seq_len))
            ax.set_yticks(range(seq_len))
            ax.set_xticklabels(tokens, rotation=60, ha="right", fontsize=8)
            ax.set_yticklabels(tokens, fontsize=8)
            ax.set_xlabel("Key Tokens")
            ax.set_ylabel("Query Tokens")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        for idx in range(num_heads, len(axes_flat)):
            axes_flat[idx].axis("off")

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
