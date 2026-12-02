# Movie Review Sentiment Analyzer (Simple RNN)

A Simple RNN model built with TensorFlow/Keras that classifies IMDB movie reviews as **positive** or **negative**, served through a small Streamlit web app.

## How it works

1. **Data:** the Keras IMDB dataset (50,000 reviews, already turned into word indexes). The top 10,000 words are kept as the vocabulary.
2. **Preprocessing:** every review is padded or cut to 500 words.
3. **Model:**
   - `Embedding(10000, 128)` turns each word index into a 128-number vector
   - `SimpleRNN(128, activation='relu')` reads the review word by word
   - `Dense(1, activation='sigmoid')` outputs a score from 0 (negative) to 1 (positive)
4. **Training:** Adam optimiser, binary cross-entropy loss, early stopping on validation loss (patience 5), 10 epochs, 20% validation split.

## Results

| Metric | Value (epoch 10) |
|---|---|
| Training accuracy | 94.1% |
| Validation accuracy | 81.1% |

The training loss jumped around in early epochs. That's a known issue with ReLU inside a plain RNN (the gradients can explode). Using `tanh`, gradient clipping, or an LSTM/GRU layer would make training steadier.

## Project files

| File | What it does |
|---|---|
| `embedding.ipynb` | Small demo of one-hot encoding and word embeddings on sample sentences |
| `simplernn.ipynb` | Loads the IMDB data, builds and trains the Simple RNN, saves the model |
| `prediction.ipynb` | Loads the saved model and predicts sentiment for an example review |
| `main.py` | Streamlit app: type a review, get Positive/Negative and the score |
| `simple_rnn_imdb.h5` | The trained model |
| `requirements.txt` | Python packages needed |

## Run it locally

```bash
git clone https://github.com/crce10244ceb-coder/movie_review_sentiment_analyzer.git
cd movie_review_sentiment_analyzer
pip install -r requirements.txt
streamlit run main.py
```

Then open the link Streamlit prints (usually http://localhost:8501), type a review and click **Classify**.

Example: *"This movie was fantastic! The acting was great and the plot was thrilling."* → **Positive**

## Tech stack

Python, TensorFlow/Keras, NumPy, Streamlit

## Author

Chris Fernandes · [LinkedIn](https://www.linkedin.com/in/chris-fernandes635)
