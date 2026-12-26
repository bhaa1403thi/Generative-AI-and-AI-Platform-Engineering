def experiment_1_compare_search():
    """Compare Sentence Transformers, TF-IDF and BM25."""
    documents = load_documents()
    texts = [clean_text(d["text"]) for d in documents]
    names = [d["source"] for d in documents]

    if not texts:
        print("No .txt files found in the data folder.")
        return

    query = input("Enter a course-material query: ").strip()
    if not query:
        print("Please enter a query.")
        return

    # Sentence Transformers
    doc_vectors = embedding_model.encode(
        texts, normalize_embeddings=True
    )
    query_vector = embedding_model.encode(
        [query], normalize_embeddings=True
    )
    embedding_scores = np.dot(doc_vectors, query_vector[0])

    # TF-IDF
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(texts)
    tfidf_query = vectorizer.transform([query])
    tfidf_scores = cosine_similarity(
        tfidf_query, tfidf_matrix
    )[0]

    # BM25
    tokenized_docs = [
        text.lower().split() for text in texts
    ]
    bm25 = BM25Okapi(tokenized_docs)
    bm25_scores = bm25.get_scores(query.lower().split())

    results = [
        ("Sentence Transformers", embedding_scores),
        ("TF-IDF", tfidf_scores),
        ("BM25", bm25_scores)
    ]

    for method, scores in results:
        print(f"\n{method} results:")
        for index in np.argsort(scores)[::-1][:3]:
            print(
                f"  {names[index]} | "
                f"score = {scores[index]:.4f}"
            )