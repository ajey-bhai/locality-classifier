import { describe, expect, test } from "vitest";
import { tokenizeAddressLike, scoreMethod5 } from "./method5";

describe("tokenizeAddressLike", () => {
  test("does not remove locality-form words (nagar/sector/phase/colony/vihar)", () => {
    const tokens = tokenizeAddressLike("p-block sanjay nagar sector 23 phase 2 colony vihar");
    expect(tokens).toContain("nagar");
    expect(tokens).toContain("sector");
    expect(tokens).toContain("phase");
    expect(tokens).toContain("colony");
    expect(tokens).toContain("vihar");
  });

  test("removes stopwords and numeric tokens", () => {
    const tokens = tokenizeAddressLike("near 201001 police station opp road 72");
    expect(tokens).not.toContain("near");
    expect(tokens).not.toContain("police");
    expect(tokens).not.toContain("station");
    expect(tokens).not.toContain("opp");
    expect(tokens).not.toContain("road");
    expect(tokens).not.toContain("201001");
    expect(tokens).not.toContain("72");
  });
});

describe("Method 5 scoring", () => {
  const mk = (locality: string) => ({
    locality,
    category: "NORMAL_AREA",
    tokens: tokenizeAddressLike(locality),
    clean_locality_str: tokenizeAddressLike(locality).join(" "),
  });

  test("MODI NAGAR matches address containing 'modi nagar'", () => {
    const out = scoreMethod5("some place modi nagar ghaziabad", [mk("MODI NAGAR"), mk("VIJAY NAGAR")]);
    expect(out.scored[0].locality.toLowerCase()).toContain("modi");
    expect(out.scored[0].score).toBeGreaterThan(0.8);
  });

  test("VIJAY NAGAR matches from 'sain vihar vijay nagar'", () => {
    const out = scoreMethod5("sain vihar vijay nagar", [mk("VIJAY NAGAR"), mk("SANJAY NAGAR")]);
    expect(out.scored[0].locality).toBe("VIJAY NAGAR");
    expect(out.scored[0].score).toBeGreaterThan(0.8);
  });

  test("SANJAY NAGAR matches from 'p-block sanjay nagar sector 23'", () => {
    const out = scoreMethod5("p-block sanjay nagar sector 23", [mk("SANJAY NAGAR"), mk("VIJAY NAGAR")]);
    expect(out.scored[0].locality).toBe("SANJAY NAGAR");
    expect(out.scored[0].score).toBeGreaterThan(0.8);
  });

  test("JAJMAU matches from 'JAAJMAU near nasir hospital' (typo tolerance)", () => {
    const out = scoreMethod5("JAAJMAU near nasir hospital", [mk("JAJMAU"), mk("KIDWAI NAGAR")]);
    expect(out.scored[0].locality).toBe("JAJMAU");
    expect(out.scored[0].score).toBeGreaterThan(0.7);
  });
});


