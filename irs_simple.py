# Simple IRS lab demo - one file you can explain line by line.
# Final project version: NLTK word_tokenize, stopwords, Porter stemmer, WordNet synonyms,
# spelling correction, TF-IDF + cosine ranking.
import html
import json
import math
import os
import re
import time
from collections import Counter, deque
from urllib.parse import urljoin, urlparse

import nltk
import requests
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

STEMMER = PorterStemmer()


def load_stopwords():
    """Use NLTK's English stopword list. Download it only if it is missing."""
    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))


STOPWORDS = load_stopwords()


def ensure_nltk_data(find_path, name):
    """Download an NLTK dataset only if it is not already on disk."""
    try:
        nltk.data.find(find_path)
    except LookupError:
        nltk.download(name, quiet=True)


ensure_nltk_data("tokenizers/punkt_tab", "punkt_tab")  # needed by word_tokenize
ensure_nltk_data("corpora/wordnet", "wordnet")          # needed for synonyms
DOCS_FILE = "documents.json"
INDEX_FILE = "inverted_index.json"
ROOT_URL = "https://docs.python.org/3/tutorial/"
TOP_K = 10  # show the best 10 results


# ---------------------------------------------------------------- preprocessing
def clean_words(text):
    """Lowercase, split with NLTK word_tokenize, drop 's, split hyphens,
    keep letters only, remove NLTK stopwords. Returns words BEFORE stemming."""
    text = text.lower()
    text = re.sub(r"'s\b", "", text)
    text = re.sub(r"s'\b", "s", text)
    text = text.replace("-", " ")
    words = []
    for token in word_tokenize(text):
        # a token can still mix letters and symbols, so keep only its letter parts
        for w in re.findall(r"[a-z]+", token):
            if w not in STOPWORDS:
                words.append(w)
    return words


def tokenize(text):
    """clean_words + Porter stemming."""
    return [STEMMER.stem(w) for w in clean_words(text)]


def strip_html(html):
    """Remove script/style blocks and all HTML tags; return plain text."""
    html = re.sub(r"(?is)<script.*?>.*?</script>", " ", html)
    html = re.sub(r"(?is)<style.*?>.*?</style>", " ", html)
    text = re.sub(r"(?s)<[^>]+>", " ", html)
    return " ".join(text.split())


def get_title(page):
    """Return the text inside <title>...</title>, or an empty string."""
    m = re.search(r"(?is)<title.*?>(.*?)</title>", page)
    if not m:
        return ""
    return " ".join(html.unescape(strip_html(m.group(1))).split())


# ---------------------------------------------------------------- crawler
class Crawler:
    """BFS crawler: same site only, delay 1s, limited depth and page count."""

    def __init__(self, root_url, max_depth=10, max_pages=30):
        self.root_url = root_url
        self.max_depth = max_depth
        self.max_pages = max_pages
        self.host = urlparse(root_url).netloc

    def crawl(self):
        """Visit pages from root_url; return list of {doc_id, url, title, text}."""
        queue = deque([(self.root_url, 0)])
        seen = {self.root_url}
        docs = []
        while queue and len(docs) < self.max_pages:
            url, depth = queue.popleft()
            print("fetching:", url)
            try:
                resp = requests.get(url, timeout=15, headers={"User-Agent": "IRS-Lab/1.0"})
                if resp.status_code != 200:
                    continue
                if "html" not in resp.headers.get("Content-Type", "").lower():
                    continue
                resp.encoding = "utf-8"  # Python docs are UTF-8; avoids odd characters
                text = strip_html(resp.text)
                title = get_title(resp.text)
            except Exception as e:
                print("  skip:", e)
                continue
            if not text:
                continue
            docs.append({"doc_id": len(docs), "url": url, "title": title, "text": text})
            if depth < self.max_depth:
                for link in self._links(resp.text, url):
                    if link not in seen:
                        seen.add(link)
                        queue.append((link, depth + 1))
            time.sleep(1)  # polite delay
        return docs

    def _links(self, html, base):
        """Collect same-site http(s) links from <a href=...>."""
        out = []
        for href in re.findall(r'href=["\']([^"\']+)["\']', html, flags=re.I):
            if href.startswith(("mailto:", "javascript:", "#")):
                continue
            abs_url = urljoin(base, href).split("#")[0]
            p = urlparse(abs_url)
            if p.scheme in ("http", "https") and p.netloc == self.host:
                out.append(abs_url)
        return out


# ---------------------------------------------------------------- index + TF-IDF
def build_index(docs):
    """Build the inverted index with term frequencies and TF-IDF weights.

    index[term] = {"df": number of docs with the term,
                   "idf": log((1 + N) / (1 + df)) + 1,
                   "postings": {doc_id: {"tf": count, "tfidf": tf * idf}}}
    Also returns the length (norm) of every document vector, needed for cosine.
    """
    n_docs = len(docs)
    counts = {}  # term -> {doc_id: tf}
    for doc in docs:
        for term, tf in Counter(tokenize(doc["text"])).items():
            counts.setdefault(term, {})[str(doc["doc_id"])] = tf

    index = {}
    doc_norms = {str(d["doc_id"]): 0.0 for d in docs}
    for term in sorted(counts):
        df = len(counts[term])
        idf = math.log((1 + n_docs) / (1 + df)) + 1  # smoothed, always > 0
        postings = {}
        for doc_id, tf in sorted(counts[term].items(), key=lambda x: int(x[0])):
            tfidf = tf * idf
            postings[doc_id] = {"tf": tf, "tfidf": round(tfidf, 6)}
            doc_norms[doc_id] += tfidf * tfidf
        index[term] = {"df": df, "idf": round(idf, 6), "postings": postings}

    for doc_id in doc_norms:
        doc_norms[doc_id] = round(math.sqrt(doc_norms[doc_id]), 6)
    return {"stemmer": "porter", "n_docs": n_docs, "doc_norms": doc_norms, "index": index}


def save_data(docs, index):
    """Write documents.json and inverted_index.json."""
    with open(DOCS_FILE, "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)
    with open(INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    print("saved", DOCS_FILE, "and", INDEX_FILE)


def load_data():
    """Load documents and index from disk (offline)."""
    with open(DOCS_FILE, "r", encoding="utf-8") as f:
        docs = json.load(f)
    with open(INDEX_FILE, "r", encoding="utf-8") as f:
        index = json.load(f)
    return docs, index


def is_new_format(docs, index):
    """Old saved files have no titles and no TF-IDF, so they must be rebuilt."""
    return (isinstance(index, dict) and index.get("stemmer") == "porter"
            and all("title" in d for d in docs))


# ---------------------------------------------------------------- spelling correction
def edit_distance(a, b):
    """Damerau-Levenshtein distance: letter edits (insert, delete, replace,
    or swap two neighbours) needed to turn a into b."""
    rows, cols = len(a) + 1, len(b) + 1
    d = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        d[i][0] = i
    for j in range(cols):
        d[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1,        # delete
                          d[i][j - 1] + 1,        # insert
                          d[i - 1][j - 1] + cost)  # replace
            # swap of two neighbouring letters, e.g. "pyhton" -> "python"
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


def correct_term(term, index):
    """If the term is not in the index, return the closest index term (max 2 edits)."""
    if term in index:
        return term
    best, best_dist = term, 3
    best_df = 0
    for word in index:
        if abs(len(word) - len(term)) > 2:
            continue
        dist = edit_distance(term, word)
        df = index[word]["df"]
        # smaller distance wins; on a tie, the more common word wins
        if dist < best_dist or (dist == best_dist and df > best_df):
            best, best_dist, best_df = word, dist, df
    return best


# ---------------------------------------------------------------- WordNet synonyms
def find_synonym(word, index):
    """Look at the WordNet synonyms (synsets) of a query word.
    Return the stem of the best synonym that is in the index, or None.

    WordNet lists the most common meaning of a word first, so earlier meanings
    are preferred. Inside one meaning, the synonym found in most documents wins.
    """
    stem = STEMMER.stem(word)
    for synset in wordnet.synsets(word):
        best, best_df = None, 0
        for lemma in synset.lemmas():
            name = lemma.name().lower()
            if "_" in name:
                continue  # skip phrases like "set_about"
            syn_stem = STEMMER.stem(name)
            if syn_stem != stem and syn_stem in index and index[syn_stem]["df"] > best_df:
                best, best_df = syn_stem, index[syn_stem]["df"]
        if best:
            return best
    return None


def prepare_query(query, index):
    """Clean the query. For a word not in the index: try WordNet synonyms first,
    then spelling correction. Returns the list of stems."""
    terms = []
    for word in clean_words(query):
        stem = STEMMER.stem(word)
        if stem in index:
            terms.append(stem)
            continue
        synonym = find_synonym(word, index)
        if synonym:
            print("  synonym: '%s' -> '%s'" % (word, synonym))
            terms.append(synonym)
            continue
        fixed = correct_term(stem, index)
        if fixed != stem:
            print("  spelling: '%s' -> '%s'" % (word, fixed))
        terms.append(fixed)
    return terms


# ---------------------------------------------------------------- retrieval
def retrieve(query, index_data):
    """Ranked retrieval: TF-IDF vectors + cosine similarity, best TOP_K results."""
    index = index_data["index"]
    terms = prepare_query(query, index)
    if not terms:
        return []

    # query vector: tf * idf for each query term that exists in the index
    query_tf = Counter(terms)
    query_vec = {}
    for term, tf in query_tf.items():
        if term in index:
            query_vec[term] = tf * index[term]["idf"]
    if not query_vec:
        return []
    query_norm = math.sqrt(sum(w * w for w in query_vec.values()))

    # dot product between the query and every document that has a query term
    scores = {}
    for term, q_weight in query_vec.items():
        for doc_id, posting in index[term]["postings"].items():
            scores[doc_id] = scores.get(doc_id, 0.0) + q_weight * posting["tfidf"]

    results = []
    for doc_id, dot in scores.items():
        doc_norm = index_data["doc_norms"][doc_id]
        if doc_norm == 0 or query_norm == 0:
            continue
        cosine = dot / (query_norm * doc_norm)
        results.append((int(doc_id), cosine))

    results.sort(key=lambda x: (-x[1], x[0]))
    return results[:TOP_K]


def boolean_search(query, index, n_docs):
    """Old lab feature: AND / OR / NOT; returns a matching doc_id list."""
    q = query.strip()
    all_ids = set(range(n_docs))

    def ids_of(part):
        # same query handling as ranked search: synonyms, then spelling correction
        ids = set()
        for term in prepare_query(part, index):
            ids |= set(int(d) for d in index.get(term, {}).get("postings", {}))
        return ids

    if " AND " in q:
        left, right = q.split(" AND ", 1)
        return sorted(ids_of(left) & set(boolean_search(right, index, n_docs)))
    if " OR " in q:
        left, right = q.split(" OR ", 1)
        return sorted(ids_of(left) | set(boolean_search(right, index, n_docs)))
    if q.startswith("NOT "):
        return sorted(all_ids - ids_of(q[4:]))
    return sorted(ids_of(q))


def is_boolean(query):
    return " AND " in query or " OR " in query or query.startswith("NOT ")


def show_ranked(docs, results, label):
    """Print the ranked results with their cosine scores."""
    print("\n===", label, "===")
    if not results:
        print("  (no matches)")
        return
    for rank, (doc_id, score) in enumerate(results, start=1):
        doc = docs[doc_id]
        print("  %2d. score=%.4f  doc_id=%d  title=%s" % (rank, score, doc_id, doc.get("title", "")))
        print("      url=%s" % doc["url"])


def show_hits(docs, ids, label):
    """Print a Boolean result list."""
    print("\n===", label, "===")
    if not ids:
        print("  (no matches)")
        return
    for i in ids:
        print("  doc_id=%s  title=%s  url=%s" % (docs[i]["doc_id"], docs[i].get("title", ""), docs[i]["url"]))


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    # Crawl once; later runs reuse the JSON files (offline demo).
    need_crawl = True
    if os.path.exists(DOCS_FILE) and os.path.exists(INDEX_FILE):
        docs, index_data = load_data()
        if is_new_format(docs, index_data):
            need_crawl = False
            print("using existing", DOCS_FILE, "and", INDEX_FILE)
        else:
            print("saved files are from an older version -> crawling and rebuilding")

    if need_crawl:
        # depth 10 as the final project asks, at most 30 pages to keep the demo short
        crawler = Crawler(ROOT_URL, max_depth=10, max_pages=30)
        docs = crawler.crawl()
        index_data = build_index(docs)
        save_data(docs, index_data)
        docs, index_data = load_data()

    n = len(docs)
    print("loaded", n, "documents,", len(index_data["index"]), "terms")
    print('Type a query (ranked search). AND / OR / NOT still work. Empty line or "quit" to exit.')

    while True:
        query = input("\nsearch> ").strip()
        if query == "" or query.lower() == "quit":
            break
        if is_boolean(query):
            show_hits(docs, boolean_search(query, index_data["index"], n), query)
        else:
            show_ranked(docs, retrieve(query, index_data), query)
