import express, { Request, Response, NextFunction } from "express";
import cors from "cors";
import dotenv from "dotenv";
import path from "path";
import fs from "fs";
import { parse } from "csv-parse";
import OpenAI from "openai";
import { METHOD_5_NAME, scoreMethod5, tokenizeAddressLike } from "./method5";

dotenv.config();

const app = express();
const port = process.env.PORT || 3000;

app.use(cors());
app.use(express.json());

type LocalityCategory =
  | "NORMAL_AREA"
  | "REJECT"
  | "HARD_NEGATIVE_AREA"
  | "SOFT_NEGATIVE_AREA"
  | "NO_MATCH"
  | string;

interface LocalityRow {
  pincode: string;
  locality: string;
  category: LocalityCategory;
}

interface LocalityEmbeddingCache {
  rows: LocalityRow[];
  embeddings: number[][];
}

interface LocalityFeatures {
  row: LocalityRow;
  normalized: string;
  tokens: string[];
}

type ConfidenceBucket = "HIGH" | "MEDIUM" | "LOW";

type MatchMethod =
  | "Address parsing + normalization algorithms (rule-based / probabilistic)"
  | "Dictionary matching at scale (Aho–Corasick / Trie)"
  | "Fuzzy string matching + token set similarity (RapidFuzz / Jaro-Winkler)"
  | "Hybrid candidate generation + reranking (IR-style)"
  | typeof METHOD_5_NAME;

const HIGH_CONFIDENCE_THRESHOLD = 0.85;
const MEDIUM_CONFIDENCE_THRESHOLD = 0.75;
const MAX_LOCALITIES_PER_PINCODE = 5000;

const CSV_PATH =
  process.env.LOCALITY_CSV_PATH ||
  path.join(
    __dirname,
    "..",
    "..",
    "Locality Master N8N - Sheet1.csv"
  );

const openai = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY,
});

let allRows: LocalityRow[] = [];
const pincodeRowsCache: Map<string, LocalityRow[]> = new Map();
const pincodeCache: Map<string, LocalityEmbeddingCache> = new Map();
const pincodeFeaturesCache: Map<string, LocalityFeatures[]> = new Map();

// Simple Trie for method 2
interface TrieNode {
  children: Map<string, TrieNode>;
  outputs: number[]; // indices of localities
}

const pincodeTrieCache: Map<string, TrieNode> = new Map();

// Inverted index for method 4
const pincodeInvertedIndex: Map<string, Map<string, Set<number>>> = new Map();

// --- Utilities ---

function normalizeHeader(header: string): string {
  return header.toLowerCase().replace(/[\s_]+/g, "");
}

function resolveColumns(headers: string[]) {
  const normalized = headers.map((h) => normalizeHeader(h));

  const find = (candidates: string[]): number => {
    for (const cand of candidates) {
      const idx = normalized.indexOf(cand);
      if (idx !== -1) return idx;
    }
    return -1;
  };

  // Note: candidates are already in "normalized" form (lowercase, no spaces/underscores)
  const pincodeIdx = find(["pincode", "pin", "postalcode"]);
  const localityIdx = find(["locality", "area", "neighbourhood", "neighborhood"]);
  const categoryIdx = find(["newareatype", "category", "areatype", "type"]);

  const missing: string[] = [];
  if (pincodeIdx === -1) missing.push("pincode");
  if (localityIdx === -1) missing.push("locality");
  if (categoryIdx === -1) missing.push("category (New_Area Type)");

  if (missing.length) {
    throw new Error(
      `Required columns not found in CSV: ${missing.join(
        ", "
      )}. Available headers: ${headers.join(", ")}`
    );
  }

  return { pincodeIdx, localityIdx, categoryIdx };
}

const ABBREVIATIONS: Record<string, string> = {
  rd: "road",
  st: "street",
  sec: "sector",
  blk: "block",
  nr: "near",
  opp: "opposite",
};

function normalizeText(input: string): string {
  let text = input.toLowerCase().trim();
  text = text.replace(/[!"#$%&'()*+,.:;<=>?@[\]^_{|}~]/g, " ");
  text = text.replace(/\s+/g, " ");

  const parts = text.split(" ");
  const expanded = parts.map((w) => ABBREVIATIONS[w] ?? w);
  return expanded.join(" ").trim();
}

// Normalization for token-based methods (remove digits too)
function normalizeForTokens(input: string): string {
  let text = input.toLowerCase();
  text = text.replace(/[0-9]/g, " ");
  text = text.replace(/[!"#$%&'()*+,.:;<=>?@[\]^_{|}~]/g, " ");
  text = text.replace(/\s+/g, " ").trim();
  return text;
}

function extractLocalitySnippetTokens(input: string): string[] {
  const tokens = tokenizeAddressLike(input);
  if (!tokens.length) return [];
  const maxTokens = 8;
  const minTokens = 4;
  const start =
    tokens.length > maxTokens ? tokens.length - maxTokens : 0;
  const snippet = tokens.slice(start);
  if (snippet.length >= minTokens) return snippet;
  return snippet;
}

function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length) {
    throw new Error("Embedding size mismatch");
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  if (!normA || !normB) return 0;
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

// Jaro distance
function jaroDistance(s1: string, s2: string): number {
  if (s1 === s2) return 1;
  const len1 = s1.length;
  const len2 = s2.length;
  if (len1 === 0 || len2 === 0) return 0;

  const matchDistance = Math.max(len1, len2) / 2 - 1;

  const s1Matches = new Array<boolean>(len1).fill(false);
  const s2Matches = new Array<boolean>(len2).fill(false);

  let matches = 0;
  let transpositions = 0;

  for (let i = 0; i < len1; i++) {
    const start = Math.max(0, Math.floor(i - matchDistance));
    const end = Math.min(len2 - 1, Math.floor(i + matchDistance));
    for (let j = start; j <= end; j++) {
      if (s2Matches[j]) continue;
      if (s1[i] !== s2[j]) continue;
      s1Matches[i] = true;
      s2Matches[j] = true;
      matches++;
      break;
    }
  }

  if (matches === 0) return 0;

  let k = 0;
  for (let i = 0; i < len1; i++) {
    if (!s1Matches[i]) continue;
    while (!s2Matches[k]) k++;
    if (s1[i] !== s2[k]) transpositions++;
    k++;
  }

  const m = matches;
  return (
    (m / len1 + m / len2 + (m - transpositions / 2) / m) / 3
  );
}

// Jaro–Winkler similarity (0..1)
function jaroWinkler(s1: string, s2: string): number {
  const jaro = jaroDistance(s1, s2);
  const prefixScale = 0.1;
  let prefix = 0;
  const maxPrefix = 4;
  for (
    let i = 0;
    i < Math.min(maxPrefix, s1.length, s2.length);
    i++
  ) {
    if (s1[i] === s2[i]) prefix++;
    else break;
  }
  return jaro + prefix * prefixScale * (1 - jaro);
}

async function getEmbedding(text: string): Promise<number[]> {
  if (!process.env.OPENAI_API_KEY) {
    throw new Error("OPENAI_API_KEY is not set");
  }

  const response = await openai.embeddings.create({
    model: "text-embedding-3-small",
    input: text,
  });
  const embedding = response.data[0]?.embedding;
  if (!embedding) {
    throw new Error("Failed to get embedding from OpenAI");
  }
  return embedding;
}

function normalizeCategory(raw: string): LocalityCategory {
  const cleaned = raw.trim().toUpperCase().replace(/\s+/g, "_");
  if (
    cleaned === "NORMAL_AREA" ||
    cleaned === "REJECT" ||
    cleaned === "HARD_NEGATIVE_AREA" ||
    cleaned === "SOFT_NEGATIVE_AREA"
  ) {
    return cleaned;
  }
  return cleaned;
}

function loadCsv(): Promise<void> {
  return new Promise((resolve, reject) => {
    const rows: LocalityRow[] = [];

    if (!fs.existsSync(CSV_PATH)) {
      return reject(
        new Error(
          `Locality CSV file not found at path: ${CSV_PATH}. Set LOCALITY_CSV_PATH if needed.`
        )
      );
    }

    const stream = fs.createReadStream(CSV_PATH);
    const parser = parse({
      delimiter: ",",
      columns: false,
      trim: true,
    });

    let headerProcessed = false;
    let indices: { pincodeIdx: number; localityIdx: number; categoryIdx: number } | null =
      null;

    parser.on("readable", () => {
      let record: string[];
      // eslint-disable-next-line no-cond-assign
      while ((record = parser.read() as string[])) {
        if (!headerProcessed) {
          indices = resolveColumns(record);
          headerProcessed = true;
          continue;
        }
        if (!indices) continue;

        const pincode = String(record[indices.pincodeIdx] ?? "").trim();
        const locality = String(record[indices.localityIdx] ?? "").trim();
        const categoryRaw = String(record[indices.categoryIdx] ?? "").trim();

        if (!pincode || !locality) continue;

        rows.push({
          pincode,
          locality,
          category: normalizeCategory(categoryRaw),
        });
      }
    });

    parser.on("error", (err) => reject(err));
    parser.on("end", () => {
      allRows = rows;
      console.log(`Loaded ${rows.length} locality rows from CSV`);
      resolve();
    });

    stream.pipe(parser);
  });
}

function getPincodeRows(pincode: string): LocalityRow[] {
  const trimmed = pincode.trim();
  const cached = pincodeRowsCache.get(trimmed);
  if (cached) return cached;

  const rows = allRows.filter((r) => r.pincode === trimmed);
  if (!rows.length) {
    throw new Error(`No localities found for pincode ${trimmed}`);
  }

  const limited =
    rows.length > MAX_LOCALITIES_PER_PINCODE
      ? rows.slice(0, MAX_LOCALITIES_PER_PINCODE)
      : rows;
  pincodeRowsCache.set(trimmed, limited);
  return limited;
}

function getPincodeFeatures(pincode: string): LocalityFeatures[] {
  const trimmed = pincode.trim();
  const cached = pincodeFeaturesCache.get(trimmed);
  if (cached) return cached;

  const rows = getPincodeRows(trimmed);
  const features: LocalityFeatures[] = rows.map((row) => {
    const normalized = normalizeForTokens(row.locality);
    const tokens = tokenizeAddressLike(row.locality);
    return { row, normalized, tokens };
  });
  pincodeFeaturesCache.set(trimmed, features);
  return features;
}

async function getPincodeCache(pincode: string): Promise<LocalityEmbeddingCache> {
  const existing = pincodeCache.get(pincode);
  if (existing) return existing;

  const rows = getPincodeRows(pincode);

  const texts = rows.map((r) => normalizeText(r.locality));
  const response = await openai.embeddings.create({
    model: "text-embedding-3-small",
    input: texts,
  });
  const embeddings = response.data.map((d) => d.embedding);

  const cacheEntry: LocalityEmbeddingCache = {
    rows,
    embeddings,
  };
  pincodeCache.set(pincode, cacheEntry);
  return cacheEntry;
}

// --- Matching methods ---

interface ScoredLocality {
  row: LocalityRow;
  score: number;
}

function method1_ruleBased(
  pincode: string,
  address: string
): ScoredLocality[] {
  const features = getPincodeFeatures(pincode);
  const snippetTokens = extractLocalitySnippetTokens(address);
  if (!snippetTokens.length || !features.length) {
    return features.map((f) => ({ row: f.row, score: 0 }));
  }
  const snippetSet = new Set(snippetTokens);

  return features.map((f) => {
    if (!f.tokens.length) return { row: f.row, score: 0 };
    let intersection = 0;
    for (const t of f.tokens) {
      if (snippetSet.has(t)) intersection++;
    }
    const denom = f.tokens.length || 1;
    const score = intersection / denom;
    return { row: f.row, score };
  });
}

function buildTrie(features: LocalityFeatures[]): TrieNode {
  const root: TrieNode = { children: new Map(), outputs: [] };
  features.forEach((f, idx) => {
    const text = f.normalized;
    if (!text) return;
    let node = root;
    for (const ch of text) {
      let child = node.children.get(ch);
      if (!child) {
        child = { children: new Map(), outputs: [] };
        node.children.set(ch, child);
      }
      node = child;
    }
    node.outputs.push(idx);
  });
  return root;
}

function getTrieForPincode(pincode: string): TrieNode {
  const trimmed = pincode.trim();
  const cached = pincodeTrieCache.get(trimmed);
  if (cached) return cached;
  const features = getPincodeFeatures(trimmed);
  const trie = buildTrie(features);
  pincodeTrieCache.set(trimmed, trie);
  return trie;
}

function method2_dictionary(
  pincode: string,
  address: string
): ScoredLocality[] {
  const features = getPincodeFeatures(pincode);
  const trie = getTrieForPincode(pincode);
  const normAddress = tokenizeAddressLike(address).join(" ");

  const bestScores: Map<number, number> = new Map();

  for (let i = 0; i < normAddress.length; i++) {
    let node: TrieNode | undefined = trie;
    let length = 0;
    for (let j = i; j < normAddress.length; j++) {
      const ch = normAddress[j];
      const child = node.children.get(ch);
      if (!child) break;
      node = child;
      length++;
      if (node.outputs.length) {
        const prevChar = i > 0 ? normAddress[i - 1] : " ";
        const nextChar =
          j + 1 < normAddress.length ? normAddress[j + 1] : " ";
        const boundaryBefore = prevChar === " ";
        const boundaryAfter = nextChar === " ";

        for (const idx of node.outputs) {
          const feat = features[idx];
          const base =
            feat.normalized.length > 0
              ? Math.min(
                  1,
                  length / feat.normalized.length
                )
              : 0;
          const bonus =
            boundaryBefore && boundaryAfter ? 0.05 : 0;
          const score = Math.min(1, base + bonus);
          const existing = bestScores.get(idx) ?? 0;
          if (score > existing) {
            bestScores.set(idx, score);
          }
        }
      }
    }
  }

  if (bestScores.size === 0) {
    return features.map((f) => ({ row: f.row, score: 0 }));
  }

  return features.map((f, idx) => ({
    row: f.row,
    score: bestScores.get(idx) ?? 0,
  }));
}

function fuzzyScore(
  query: string,
  target: string
): number {
  if (!query || !target) return 0;
  const q = normalizeForTokens(query);
  const t = normalizeForTokens(target);
  if (!q || !t) return 0;
  return jaroWinkler(q, t);
}

function method3_fuzzy(
  pincode: string,
  address: string
): ScoredLocality[] {
  const features = getPincodeFeatures(pincode);
  const snippetTokens = extractLocalitySnippetTokens(address);
  const snippet = snippetTokens.join(" ");
  return features.map((f) => ({
    row: f.row,
    score: fuzzyScore(snippet || address, f.row.locality),
  }));
}

function buildInvertedIndex(
  pincode: string
): Map<string, Set<number>> {
  const trimmed = pincode.trim();
  const cached = pincodeInvertedIndex.get(trimmed);
  if (cached) return cached;

  const features = getPincodeFeatures(trimmed);
  const index = new Map<string, Set<number>>();

  features.forEach((f, idx) => {
    for (const token of f.tokens) {
      if (!token) continue;
      let set = index.get(token);
      if (!set) {
        set = new Set<number>();
        index.set(token, set);
      }
      set.add(idx);
    }
  });

  pincodeInvertedIndex.set(trimmed, index);
  return index;
}

function method4_hybrid(
  pincode: string,
  address: string
): ScoredLocality[] {
  const features = getPincodeFeatures(pincode);
  const index = buildInvertedIndex(pincode);
  const snippetTokens = extractLocalitySnippetTokens(address);
  if (!snippetTokens.length) {
    return features.map((f) => ({ row: f.row, score: 0 }));
  }

  const candidateScores: Map<number, number> = new Map();
  const tokenSet = new Set(snippetTokens);

  for (const token of tokenSet) {
    const postings = index.get(token);
    if (!postings) continue;
    for (const idx of postings) {
      const feat = features[idx];
      const current = candidateScores.get(idx) ?? 0;
      const tokenOverlap = feat.tokens.filter((t) =>
        tokenSet.has(t)
      ).length;
      const denom = feat.tokens.length || 1;
      const score = tokenOverlap / denom;
      if (score > current) {
        candidateScores.set(idx, score);
      }
    }
  }

  const candidates = Array.from(candidateScores.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, 30)
    .map(([idx]) => idx);

  if (!candidates.length) {
    return features.map((f) => ({ row: f.row, score: 0 }));
  }

  const snippet = snippetTokens.join(" ");

  const scored: ScoredLocality[] = candidates.map((idx) => {
    const feat = features[idx];
    const score = fuzzyScore(
      snippet || address,
      feat.row.locality
    );
    return { row: feat.row, score };
  });

  const base: ScoredLocality[] = features.map((f) => ({
    row: f.row,
    score: 0,
  }));

  scored.forEach((s) => {
    const i = features.findIndex(
      (f) => f.row === s.row
    );
    if (i >= 0) base[i].score = s.score;
  });

  return base;
}

function embeddingsMethod(
  cache: LocalityEmbeddingCache,
  normalizedAddress: string
): ScoredLocality[] {
  return [];
}

function computeFromEmbeddings(
  cache: LocalityEmbeddingCache,
  normalizedAddress: string,
  addressEmbedding: number[]
): ScoredLocality[] {
  const scores = cache.embeddings.map((emb) =>
    cosineSimilarity(addressEmbedding, emb)
  );
  return scores.map((score, idx) => ({
    row: cache.rows[idx],
    score,
  }));
}

function buildFinalResponse(
  scored: ScoredLocality[],
  opts?: { zeroOutOnLow?: boolean }
) {
  const sorted = [...scored].sort(
    (a, b) => b.score - a.score
  );

  const topMatches = sorted.slice(0, 5).map((s) => ({
    locality: s.row.locality,
    category: s.row.category,
    score: s.score,
  }));

  const best = sorted[0];
  let matched_locality_name: string | null = null;
  let matched_locality_category: LocalityCategory = "NO_MATCH";
  let confidence_score = best ? best.score : 0;
  let confidence_bucket: ConfidenceBucket = "LOW";
  let contains_hard_negative = false;
  let contains_soft_negative = false;

  if (confidence_score >= HIGH_CONFIDENCE_THRESHOLD) {
    confidence_bucket = "HIGH";
  } else if (confidence_score >= MEDIUM_CONFIDENCE_THRESHOLD) {
    confidence_bucket = "MEDIUM";
  } else {
    confidence_bucket = "LOW";
  }

  if (confidence_bucket === "LOW") {
    matched_locality_name = null;
    matched_locality_category = "NO_MATCH";
    if (opts?.zeroOutOnLow) {
      confidence_score = 0;
    }
  } else if (best) {
    matched_locality_name = best.row.locality;
    matched_locality_category = best.row.category;
  }

  if (matched_locality_category === "HARD_NEGATIVE_AREA") {
    contains_hard_negative = true;
  } else if (
    matched_locality_category === "SOFT_NEGATIVE_AREA"
  ) {
    contains_soft_negative = true;
  }

  return {
    contains_hard_negative,
    contains_soft_negative,
    matched_locality_name,
    matched_locality_category,
    confidence_score,
    confidence_bucket,
    top_matches: topMatches,
  };
}

// --- Routes ---

app.post(
  "/match-locality",
  async (req: Request, res: Response, next: NextFunction) => {
    try {
      const { pincode, address, method } = req.body || {};

      if (!pincode || typeof pincode !== "string" || !pincode.trim()) {
        return res.status(400).json({ error: "pincode is required and must be a string" });
      }
      if (!address || typeof address !== "string" || !address.trim()) {
        return res.status(400).json({ error: "address is required and must be a string" });
      }

      if (!allRows.length) {
        return res.status(500).json({ error: "Locality data is not loaded yet" });
      }

      try {
        // Ensure we have candidates for this pincode (and respect max limit)
        getPincodeRows(pincode);
      } catch (err) {
        return res.status(400).json({ error: (err as Error).message });
      }

      const selectedMethod: MatchMethod | "EMBEDDINGS_DEFAULT" =
        method ||
        "EMBEDDINGS_DEFAULT";

      let scored: ScoredLocality[];
      let extra: any = undefined;

      if (
        selectedMethod ===
        "Address parsing + normalization algorithms (rule-based / probabilistic)"
      ) {
        scored = method1_ruleBased(pincode, address);
      } else if (
        selectedMethod ===
        "Dictionary matching at scale (Aho–Corasick / Trie)"
      ) {
        scored = method2_dictionary(pincode, address);
      } else if (
        selectedMethod ===
        "Fuzzy string matching + token set similarity (RapidFuzz / Jaro-Winkler)"
      ) {
        scored = method3_fuzzy(pincode, address);
      } else if (
        selectedMethod ===
        "Hybrid candidate generation + reranking (IR-style)"
      ) {
        scored = method4_hybrid(pincode, address);
      } else if (selectedMethod === METHOD_5_NAME) {
        const rows = getPincodeRows(pincode);
        const candidates = rows.map((r) => {
          const tokens = tokenizeAddressLike(r.locality);
          return {
            locality: r.locality,
            category: r.category,
            tokens,
            clean_locality_str: tokens.join(" "),
          };
        });
        const out = scoreMethod5(address, candidates);
        const rowByName = new Map(rows.map((r) => [r.locality, r]));
        scored = out.scored.map((s) => ({
          row: rowByName.get(s.locality) ?? { pincode, locality: s.locality, category: s.category },
          score: s.score,
        }));
        extra = { locality_dictionary_used: out.locality_dictionary_used };
      } else {
        const cache = await getPincodeCache(pincode.trim());
        const normalizedAddress = normalizeText(address);
        const addressEmbedding = await getEmbedding(normalizedAddress);
        scored = computeFromEmbeddings(
          cache,
          normalizedAddress,
          addressEmbedding
        );
      }

      const base = buildFinalResponse(scored, {
        zeroOutOnLow: selectedMethod === METHOD_5_NAME,
      });
      return res.json(extra ? { ...base, ...extra } : base);
    } catch (err) {
      next(err);
    }
  }
);

// Health check
app.get("/health", (_req: Request, res: Response) => {
  res.json({ status: "ok" });
});

// Error handler
app.use(
  // eslint-disable-next-line @typescript-eslint/no-unused-vars
  (err: any, _req: Request, res: Response, _next: NextFunction) => {
    console.error(err);
    res.status(500).json({ error: "Internal server error" });
  }
);

loadCsv()
  .then(() => {
    app.listen(port, () => {
      console.log(`Server listening on http://localhost:${port}`);
    });
  })
  .catch((err) => {
    console.error("Failed to load CSV:", err);
    process.exit(1);
  });


