export const METHOD_5_NAME = "Token/window fuzzy max (address n-grams)" as const;

// STOPWORDS as specified (do NOT include locality-form words like nagar/colony/sector/etc)
const STOPWORDS = new Set([
  "near",
  "nr",
  "opposite",
  "opp",
  "behind",
  "front",
  "of",
  "f/o",
  "b/h",
  "road",
  "rd",
  "street",
  "st",
  "lane",
  "ln",
  "gali",
  "marg",
  "chowk",
  "flat",
  "flr",
  "floor",
  "apartment",
  "apt",
  "building",
  "bldg",
  "tower",
  "heights",
  "hts",
  "hospital",
  "hosp",
  "school",
  "college",
  "bank",
  "petrol",
  "pump",
  "police",
  "station",
  "ps",
  "thana",
  "post",
  "office",
  "po",
  "district",
  "dist",
  "tehsil",
  "taluka",
  "pincode",
  "pin",
  "null",
  "undefined",
]);

export function tokenizeAddressLike(input: string): string[] {
  // normalize: lowercase, remove punctuation, collapse whitespace
  let text = (input ?? "").toLowerCase();
  text = text.replace(/[!"#$%&'()*+,.:;<=>?@[\]^_{|}~]/g, " ");
  text = text.replace(/\s+/g, " ").trim();
  if (!text) return [];

  const tokens = text
    .split(" ")
    .map((t) => t.trim())
    .filter(Boolean)
    // drop numeric tokens
    .filter((t) => !/^\d+$/.test(t))
    // drop STOPWORDS
    .filter((t) => !STOPWORDS.has(t))
    // keep tokens length >= 2
    .filter((t) => t.length >= 2);

  return tokens;
}

function uniqueSortedTokens(tokens: string[]): string[] {
  return Array.from(new Set(tokens)).sort();
}

function levenshtein(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;

  const dp = new Array<number>(n + 1);
  for (let j = 0; j <= n; j++) dp[j] = j;

  for (let i = 1; i <= m; i++) {
    let prev = dp[0];
    dp[0] = i;
    for (let j = 1; j <= n; j++) {
      const temp = dp[j];
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      dp[j] = Math.min(dp[j] + 1, dp[j - 1] + 1, prev + cost);
      prev = temp;
    }
  }
  return dp[n];
}

function ratio(a: string, b: string): number {
  if (!a && !b) return 100;
  const dist = levenshtein(a, b);
  const maxLen = Math.max(a.length, b.length);
  if (maxLen === 0) return 100;
  return Math.round((1 - dist / maxLen) * 100);
}

// Token set ratio (0..100) inspired by RapidFuzz behavior.
export function tokenSetRatio(a: string, b: string): number {
  const aTokens = uniqueSortedTokens(tokenizeAddressLike(a));
  const bTokens = uniqueSortedTokens(tokenizeAddressLike(b));

  if (!aTokens.length || !bTokens.length) return 0;

  const aSet = new Set(aTokens);
  const bSet = new Set(bTokens);

  const common: string[] = [];
  const aDiff: string[] = [];
  const bDiff: string[] = [];

  for (const t of aTokens) {
    if (bSet.has(t)) common.push(t);
    else aDiff.push(t);
  }
  for (const t of bTokens) {
    if (!aSet.has(t)) bDiff.push(t);
  }

  const commonStr = common.join(" ");
  const aCombined = [...common, ...aDiff].join(" ");
  const bCombined = [...common, ...bDiff].join(" ");

  // max of a few comparisons, like token_set_ratio
  return Math.max(ratio(commonStr, aCombined), ratio(commonStr, bCombined), ratio(aCombined, bCombined));
}

export function buildWindows(tokens: string[], maxN: 4): string[] {
  const windows: string[] = [];
  for (let n = 1; n <= maxN; n++) {
    for (let i = 0; i + n <= tokens.length; i++) {
      windows.push(tokens.slice(i, i + n).join(" "));
    }
  }
  return windows;
}

export interface Method5LocalityDict {
  [localityName: string]: string[];
}

export interface Method5Candidate {
  locality: string;
  clean_locality_str: string;
  tokens: string[];
  category: string;
}

export function scoreMethod5(
  address: string,
  candidates: Method5Candidate[]
): { scored: Array<{ locality: string; category: string; score: number }>; locality_dictionary_used: Method5LocalityDict } {
  const addressTokens = tokenizeAddressLike(address);
  const lastTokens = addressTokens.slice(-15);
  const windows = buildWindows(lastTokens, 4);

  const locality_dictionary_used: Method5LocalityDict = {};

  const scored = candidates.map((c) => {
    locality_dictionary_used[c.locality] = c.tokens;
    let best = 0;
    for (const w of windows) {
      const s = tokenSetRatio(w, c.clean_locality_str) / 100;
      if (s > best) best = s;
      if (best >= 0.99) break;
    }
    return { locality: c.locality, category: c.category, score: best };
  });

  scored.sort((a, b) => b.score - a.score);
  return { scored, locality_dictionary_used };
}


