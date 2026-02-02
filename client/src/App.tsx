import React, { useState } from "react";

interface MatchResponse {
  contains_hard_negative: boolean;
  contains_soft_negative: boolean;
  matched_locality_name: string | null;
  matched_locality_category: string;
  confidence_score: number;
  confidence_bucket: "HIGH" | "MEDIUM" | "LOW";
  top_matches: {
    locality: string;
    category: string;
    score: number;
  }[];
  error?: string;
}

const App: React.FC = () => {
  const [pincode, setPincode] = useState("");
  const [address, setAddress] = useState("");
  const [method, setMethod] = useState<
    | "Address parsing + normalization algorithms (rule-based / probabilistic)"
    | "Dictionary matching at scale (Aho–Corasick / Trie)"
    | "Fuzzy string matching + token set similarity (RapidFuzz / Jaro-Winkler)"
    | "Hybrid candidate generation + reranking (IR-style)"
    | "Token/window fuzzy max (address n-grams)"
  >("Address parsing + normalization algorithms (rule-based / probabilistic)");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<MatchResponse | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setResult(null);

    if (!pincode.trim() || !address.trim()) {
      setError("Pincode and address are required.");
      return;
    }

    setLoading(true);
    try {
      const res = await fetch("http://localhost:3000/match-locality", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ pincode, address, method }),
      });

      const data = (await res.json()) as MatchResponse;

      if (!res.ok) {
        setError(data.error || "Request failed");
      } else {
        setResult(data);
      }
    } catch (err) {
      console.error(err);
      setError("Network or server error");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-root">
      <div className="card">
        <h1>Locality Matcher</h1>
        <p className="subtitle">
          Enter a pincode and raw address to see the best matching locality using embeddings.
        </p>

        <form onSubmit={handleSubmit} className="form">
          <label className="field">
            <span>Method</span>
            <select
              value={method}
              onChange={(e) =>
                setMethod(
                  e.target.value as typeof method
                )
              }
            >
              <option>
                Address parsing + normalization algorithms (rule-based / probabilistic)
              </option>
              <option>
                Dictionary matching at scale (Aho–Corasick / Trie)
              </option>
              <option>
                Fuzzy string matching + token set similarity (RapidFuzz / Jaro-Winkler)
              </option>
              <option>
                Hybrid candidate generation + reranking (IR-style)
              </option>
              <option>
                Token/window fuzzy max (address n-grams)
              </option>
            </select>
          </label>

          <label className="field">
            <span>Pincode</span>
            <input
              type="text"
              value={pincode}
              onChange={(e) => setPincode(e.target.value)}
              placeholder="e.g. 560103"
            />
          </label>

          <label className="field">
            <span>Raw address</span>
            <textarea
              value={address}
              onChange={(e) => setAddress(e.target.value)}
              rows={4}
              placeholder="Flat 201, XYZ Residency, Near ABC Road..."
            />
          </label>

          <button type="submit" disabled={loading}>
            {loading ? "Matching..." : "Match Locality"}
          </button>
        </form>

        {error && <div className="error">{error}</div>}

        {result && !error && (
          <div className="result">
            <h2>Match Result</h2>
            <div className="highlights">
              <div>
                <span className="label">Matched locality:</span>
                <span className="value">
                  {result.matched_locality_name ?? "NO_MATCH"}
                </span>
              </div>
              <div>
                <span className="label">Category:</span>
                <span className={`badge badge-${result.matched_locality_category}`}>
                  {result.matched_locality_category}
                </span>
              </div>
              <div>
                <span className="label">Confidence:</span>
                <span className="value">
                  {(result.confidence_score || 0).toFixed(3)} (
                  {result.confidence_bucket})
                </span>
              </div>
              <div>
                <span className="label">Flags:</span>
                <span className="value">
                  hard_negative: {String(result.contains_hard_negative)} | soft_negative:{" "}
                  {String(result.contains_soft_negative)}
                </span>
              </div>
            </div>

            <h3>Raw JSON</h3>
            <pre className="json">
              {JSON.stringify(result, null, 2)}
            </pre>
          </div>
        )}
      </div>
    </div>
  );
};

export default App;


