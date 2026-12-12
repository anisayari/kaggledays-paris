"""Fit monthly sales descriptors on one training partition at a time."""

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA, LatentDirichletAllocation, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

COUNT_COLUMNS = (
    "macro_function", "function", "sub_function", "model",
    "aesthetic_sub_line", "macro_material", "color",
)


def product_counts(frames):
    """Count training products only. Unseen values have count zero."""
    counts = {name: frames[0][name].value_counts(dropna=False) for name in COUNT_COLUMNS}
    return [np.column_stack([frame[name].map(freq).fillna(0) for name, freq in counts.items()])
            for frame in frames]


def _project(frames, columns):
    """Impute with training means and reduce the dimensionality if possible."""
    columns = list(columns)
    means = frames[0][columns].mean().fillna(0)
    values = [frame[columns].fillna(means).to_numpy(dtype=float) for frame in frames]
    if min(values[0].shape) <= 1 or not np.any(np.ptp(values[0], axis=0)):
        return values
    model = PCA(n_components=min(16, *values[0].shape), random_state=42).fit(values[0])
    return [model.transform(data) for data in values]


def _topics(frames):
    texts = [frame["en_US_description"].fillna("") for frame in frames]
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    # An inner split may contain no terms after stop-word removal.
    analyze = vectorizer.build_analyzer()
    if not any(analyze(text) for text in texts[0]):
        return [np.zeros((len(data), 1)) for data in texts]
    words = vectorizer.fit_transform(texts[0])
    model = LatentDirichletAllocation(n_components=16, random_state=42, n_jobs=1).fit(words)
    return [model.transform(words), *(model.transform(vectorizer.transform(data)) for data in texts[1:])]


def _categories(frames, columns):
    values = [frame[list(columns)].fillna("").astype(str) for frame in frames]
    encoder = OneHotEncoder(handle_unknown="ignore").fit(values[0])
    encoded = [encoder.transform(data) for data in values]
    if min(encoded[0].shape) <= 1 or len(values[0].drop_duplicates()) == 1:
        return [matrix.toarray() for matrix in encoded]
    model = TruncatedSVD(n_components=min(32, *encoded[0].shape), random_state=42).fit(encoded[0])
    return [model.transform(matrix) for matrix in encoded]


@dataclass(frozen=True)
class MonthlyFeatures:
    images: list
    numeric: list
    categorical: list
    raw: list
    counts: bool = False

    def __call__(self, train, valid, test):
        frames = [train, valid] if test is None else [train, valid, test]
        blocks = [_topics(frames)]
        for columns in (self.images, self.numeric):
            if columns:
                blocks.append(_project(frames, columns))
        if self.categorical:
            blocks.append(_categories(frames, self.categorical))
        if self.counts:
            blocks.append(product_counts(frames))
        blocks.append([frame[self.raw].to_numpy(dtype=float) for frame in frames])
        matrices = [np.column_stack(parts) for parts in zip(*blocks, strict=True)]
        return matrices[0], matrices[1], matrices[2] if test is not None else None
