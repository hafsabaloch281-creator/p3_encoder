# p3_encoder
# Student Counselling Emotion & Attention App (`p3_encoder`)

Streamlit web application for emotion classification and multi-head self-attention visualization using `distilbert-base-uncased` fine-tuned on `dair-ai/emotion`.

## Hugging Face Hub Model
- **Model & Tokenizer:** https://huggingface.co/Ahm-d18/distilbert-emotion

## Features
- **Tab 1 (Classifier):** Predicts emotion (`sadness`, `joy`, `love`, `anger`, `fear`, `surprise`), confidence score, and probability bar chart across all 6 classes.
- **Tab 2 (Attention):** Interactive layer slider and grid of attention heatmaps for every head in the selected layer with tokens on both axes (`output_attentions=True`).
