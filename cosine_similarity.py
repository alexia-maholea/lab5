import json
import re
import sys
import html

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

DATASET = sys.argv[1] if len(sys.argv) > 1 else "tesco_sample.json"

DOMAIN_STOPWORDS = {
    "tesco", "information", "return", "address", "uk", "ltd", "store", "pack",
    "product", "products", "please", "use", "contact", "customer", "services",
    "welwyn", "garden", "city", "gaz", "box", "recycling", "recycle", "info",
    "card", "description", "sleeve", "attachment", "size",
}
STOPWORDS = ENGLISH_STOP_WORDS.union(DOMAIN_STOPWORDS)


def strip_html(raw: str) -> str:
    """elimina tag-urile HTML si entitatile"""
    text = BeautifulSoup(raw or "", "html.parser").get_text(separator=" ")
    return html.unescape(text)


def preprocess(text: str) -> str:
    """pipeline: lowercase -> scoate cifre/caractere speciale -> stopwords -> lematizare simpla"""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [t for t in text.split() if len(t) > 2 and t not in STOPWORDS]
    tokens = [lemmatize(t) for t in tokens]
    return " ".join(tokens)


def lemmatize(token: str) -> str:
    """letimzare simpla"""
    if LEMMATIZER is not None:
        return LEMMATIZER.lemmatize(token)
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        return token[:-1]
    return token


try:
    from nltk.stem import WordNetLemmatizer
    LEMMATIZER = WordNetLemmatizer()
    LEMMATIZER.lemmatize("tests")
except Exception:
    LEMMATIZER = None


def main():
    # incarcare dataset
    with open(DATASET, encoding="utf-8") as f:
        products = json.load(f)
    df = pd.DataFrame(products)[["name", "breadcrumbs", "description"]]
    df = df[df["description"].notna()]
    df = df.drop_duplicates(subset="name").reset_index(drop=True)  # dataset-ul are produse duplicate

    # curatare HTML + preprocesare
    df["clean_text"] = df["description"].apply(strip_html)
    df["processed"] = df["clean_text"].apply(preprocess)
    df = df[df["processed"].str.split().str.len() >= 5].reset_index(drop=True)
    print(f"Produse procesate: {len(df)}")

    # vectorizare TF-IDF
    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform(df["processed"])
    print(f"Dimensiune vocabular: {len(vectorizer.vocabulary_)}")

    # matricea de cosine similarity
    sim = cosine_similarity(tfidf)
    sim_df = pd.DataFrame(sim, index=df["name"], columns=df["name"])
    sim_df.round(4).to_csv("similarity_matrix.csv")
    print("Matricea de similaritate salvata in similarity_matrix.csv")
    print(sim_df.iloc[:5, :5].round(3))

    # top perechi cele mai asemanatoare
    iu = np.triu_indices_from(sim, k=1)
    pairs = pd.DataFrame({"i": iu[0], "j": iu[1], "score": sim[iu]})
    pairs = pairs[pairs["score"] < 0.999]
    pairs = pairs.sort_values("score", ascending=False).head(15)
    print("\nTop 15 perechi de produse asemanatoare:")
    for _, r in pairs.iterrows():
        print(f"  {r.score:.3f} | {df.name[int(r.i)]}  <->  {df.name[int(r.j)]}")

    # recomandari pentru un produs dat
    def recommend(idx, k=5):
        order = np.argsort(-sim[idx])
        order = [o for o in order if o != idx][:k]
        return [(df.name[o], sim[idx, o]) for o in order]

    query = df.index[df["name"].str.startswith("Bondi Sands Aero")][0]
    print(f"\nRecomandari pentru: {df.name[query]}")
    for name, score in recommend(query):
        print(f"  {score:.3f} | {name}")


if __name__ == "__main__":
    main()
