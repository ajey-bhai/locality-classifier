## Locality Search Embedding Demo

This is a small full-stack web app that uses OpenAI embeddings to match a raw address string to a locality from a CSV master file, filtered by pincode.

### Features

- **Embedding-based matching** using `text-embedding-3-small` (no simple string contains or fuzzy match).
- **CSV-backed locality master** loaded at server startup and cached in memory.
- **Per-pincode embedding cache** so localities under the same pincode are only embedded once.
- **Confidence thresholds** and mapping to `HIGH` / `MEDIUM` / `LOW` buckets.
- **Flags for hard/soft negative areas** based on locality category.

### Prerequisites

- Node.js 18+ and npm.
- An OpenAI API key with access to the `text-embedding-3-small` model.
- Your CSV file placed at:
  - `Locality Master N8N - Sheet1.csv` in the project root (same level as this `README.md`), or
  - Set `LOCALITY_CSV_PATH` in the server environment to the correct absolute/relative path.

The CSV is expected to contain at least:

- `Pincode` (or similar)
- `Locality` (or similar)
- `New_Area Type` / category column (or similar)

The server resolves these column names case-insensitively and treats spaces/underscores as equivalent (e.g. `New_Area Type`, `new area_type`, etc.).

### 1. Setup

From the project root (`Locality search`):

```bash
npm install
npm install --prefix server
npm install --prefix client
```

> Or use the helper script:
>
> ```bash
> npm run install:all
> ```

### 2. Configure environment

Create a `.env` file inside the `server` folder:

```bash
cd server
cat <<EOF > .env
OPENAI_API_KEY=your_openai_key_here
# Optional: override CSV path if needed
# LOCALITY_CSV_PATH=/absolute/path/to/your/Locality\ Master\ N8N\ -\ Sheet1.csv
EOF
```

**Do not** commit your real `.env` file.

### 3. Run the app in development

From the project root:

```bash
npm run dev
```

This will:

- start the **server** (Express + TypeScript) on `http://localhost:3000`
- start the **client** (React + Vite) on `http://localhost:5173`

Open `http://localhost:5173` in your browser.

### 4. API: `POST /match-locality`

**URL:** `http://localhost:3000/match-locality`

**Body:**

```json
{
  "pincode": "560103",
  "address": "Flat 201, XYZ Residency, Near ABC Road",
  "method": "Address parsing + normalization algorithms (rule-based / probabilistic)"
}
```

**Response:**

```json
{
  "contains_hard_negative": false,
  "contains_soft_negative": false,
  "matched_locality_name": "Some Locality",
  "matched_locality_category": "NORMAL_AREA",
  "confidence_score": 0.89,
  "confidence_bucket": "HIGH",
  "top_matches": [
    { "locality": "Some Locality", "category": "NORMAL_AREA", "score": 0.89 }
  ]
}
```

Details:

- Localities are first **filtered by exact pincode**.
- Each candidate locality string is **normalized**, embedded once, and cached per pincode.
- The input address is normalized and embedded on each request.
- **Cosine similarity** is computed between the address embedding and each locality embedding.
- The highest similarity is used as `confidence_score`.
- Confidence bucket:
  - `HIGH` if `score >= 0.85`
  - `MEDIUM` if `0.75 <= score < 0.85`
  - `LOW` if `score < 0.75`
- If `score < 0.75`, the app returns `matched_locality_category = "NO_MATCH"` and `matched_locality_name = null`, but still includes `top_matches` for debugging.
- Category mapping to flags:
  - `HARD_NEGATIVE_AREA` ⇒ `contains_hard_negative = true`
  - `SOFT_NEGATIVE_AREA` ⇒ `contains_soft_negative = true`
  - `REJECT`, `NORMAL_AREA` ⇒ both flags `false`

### 5. Frontend behavior

The React UI (Vite app):

- Simple form with:
  - **Method** dropdown (see below)
  - **Pincode** text input
  - **Raw address** textarea
- On submit it calls `POST http://localhost:3000/match-locality`.
- Renders:
  - Highlighted `matched_locality_name`, `matched_locality_category`, and `confidence_score` + bucket.
  - The full JSON response in a pretty-printed block.

#### Matching methods

The **Method** dropdown controls how candidates are matched (all methods still:
filter by pincode, score candidates, apply the same confidence thresholds, and
return the same response schema).

Available values:

1. **Address parsing + normalization algorithms (rule-based / probabilistic)**  
   - Parses and normalizes the address, removes common address stopwords, and
     extracts a "locality snippet" from the last 4–8 tokens.  
   - Scores each locality in the same pincode by token overlap with this snippet.

2. **Dictionary matching at scale (Aho–Corasick / Trie)**  
   - Builds a trie of all normalized locality strings for that pincode and
     scans the normalized address in one pass.  
   - Scores based on matched character length (with a small token-boundary bonus).

3. **Fuzzy string matching + token set similarity (RapidFuzz / Jaro-Winkler)**  
   - Uses a Jaro–Winkler style fuzzy similarity between a locality snippet and
     each candidate locality, returning scores in 0..1.

4. **Hybrid candidate generation + reranking (IR-style)**  
   - Builds a simple token-based inverted index per pincode to quickly generate
     candidates from the locality snippet.  
   - Takes the top 30 candidates and reranks them using the same fuzzy score
     as method (3).

5. **Token/window fuzzy max (address n-grams)**  
   - Tokenizes the address (with a stopword list that preserves locality-form words
     like “nagar/sector/colony/phase/vihar”) and takes the last 15 tokens.  
   - Builds contiguous 1–4 token windows and scores each locality by the maximum
     token-set similarity across windows.  
   - Response includes an extra debug field: `locality_dictionary_used`.

If the `method` field is omitted in the API request, the backend falls back to
the original **embedding-based** method using `text-embedding-3-small`.

### 6. Notes

- The server limits per-pincode candidates to **5000 rows**; if more exist, only the first 5000 are used.
- Embeddings are **cached in memory** per pincode; restarting the server will rebuild the cache on demand.
- Input validation:
  - Missing/empty `pincode` or `address` ⇒ `400` with an error message.
  - Unknown `pincode` (no rows in CSV) ⇒ `400` with a clear error message.


