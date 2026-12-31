import type { CitationResponse } from "./types";

export interface AnswerSegment {
  type: "text" | "citation";
  content: string;
  citationIndex?: number;
  chunkId?: string;
}

const BRACKET_CITATION_RE = /\[([^\[\]]{4,140})\]/g;
const REDACTION_PLACEHOLDERS = new Set([
  "REDACTED_SA_ID",
  "REDACTED_EMAIL",
  "REDACTED_PHONE",
  "INSUFFICIENT_CONTEXT",
]);

function normalize(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
}

function extractSectionTokens(text: string): string[] {
  const matches = text.match(/(?:section|sec\.?|chapter|clause)\s*\d+(?:\.\d+)?/gi);
  if (!matches) return [];
  return matches.map((m) =>
    m
      .toLowerCase()
      .replace(/^sec\.?\s*/, "section ")
      .replace(/\s+/g, " ")
      .trim(),
  );
}

/**
 * Find the best matching retrieved citation index for an inline bracketed citation label.
 */
export function matchCitationIndex(
  label: string,
  citations: readonly CitationResponse[],
): number | null {
  if (citations.length === 0) return null;

  const trimmed = label.trim();
  if (REDACTION_PLACEHOLDERS.has(trimmed.toUpperCase())) {
    return null;
  }

  // Handle direct numeric reference like [Chunk 2] or [1]
  const chunkNumMatch = /^(?:chunk\s*)?(\d+)$/i.exec(trimmed);
  if (chunkNumMatch) {
    const idx = Number.parseInt(chunkNumMatch[1], 10) - 1;
    if (idx >= 0 && idx < citations.length) {
      return idx;
    }
  }

  const normalizedLabel = normalize(trimmed);
  const labelSections = extractSectionTokens(trimmed);

  let bestIndex = -1;
  let bestScore = 0;

  citations.forEach((citation, idx) => {
    let score = 0;
    const normTitle = normalize(citation.document_title);
    const normSource = normalize(citation.source_file);
    const normSection = citation.section_ref ? normalize(citation.section_ref) : "";
    const normSnippet = normalize(citation.snippet);

    // Exact or partial section match carries highest weight
    if (normSection && normalizedLabel.includes(normSection)) {
      score += 8;
    }
    for (const sec of labelSections) {
      if (normSection && (normSection.includes(sec) || sec.includes(normSection))) {
        score += 9;
      } else if (normSnippet.includes(sec)) {
        score += 4;
      }
      // Match section number alone if document matches
      const numMatch = /\d+(?:\.\d+)?/.exec(sec);
      if (numMatch && normSection.includes(numMatch[0])) {
        score += 5;
      }
    }

    // Document title or statutory acronym match
    const docHints: Array<[string, string]> = [
      ["popia", "popia"],
      ["personal information", "popia"],
      ["bcea", "bcea"],
      ["basic conditions", "bcea"],
      ["internal", "internal"],
      ["pol sec ai", "internal"],
      ["security policy", "internal"],
    ];

    for (const [needle, docKey] of docHints) {
      if (
        normalizedLabel.includes(needle) &&
        (normTitle.includes(docKey) || normSource.includes(docKey))
      ) {
        score += 5;
      }
    }

    // General word overlap with title
    const words = normalizedLabel.split(" ").filter((w) => w.length >= 4);
    for (const word of words) {
      if (normTitle.includes(word)) {
        score += 1;
      }
    }

    if (score > bestScore) {
      bestScore = score;
      bestIndex = idx;
    }
  });

  if (bestIndex >= 0 && bestScore >= 4) {
    return bestIndex;
  }

  // Only treat as citation if it looks like a statutory/policy citation
  const looksLikeCitation =
    /\b(?:section|sec\.?|chapter|popia|bcea|act|policy|pol-sec|chunk)\b/i.test(trimmed);
  return looksLikeCitation ? 0 : null;
}

/**
 * Split an LLM answer into plain text and interactive inline citation chips.
 */
export function parseAnswerWithCitations(
  answer: string,
  citations: readonly CitationResponse[],
): AnswerSegment[] {
  if (!answer) return [];

  const segments: AnswerSegment[] = [];
  let lastIndex = 0;

  for (const match of answer.matchAll(BRACKET_CITATION_RE)) {
    const fullMatch = match[0];
    const innerLabel = match[1];
    const startIndex = match.index ?? 0;

    const matchedIdx = matchCitationIndex(innerLabel, citations);
    if (matchedIdx === null) {
      continue;
    }

    if (startIndex > lastIndex) {
      segments.push({
        type: "text",
        content: answer.slice(lastIndex, startIndex),
      });
    }

    segments.push({
      type: "citation",
      content: innerLabel.trim(),
      citationIndex: matchedIdx,
      chunkId: citations[matchedIdx]?.chunk_id,
    });

    lastIndex = startIndex + fullMatch.length;
  }

  if (lastIndex < answer.length) {
    segments.push({
      type: "text",
      content: answer.slice(lastIndex),
    });
  }

  return segments.length > 0 ? segments : [{ type: "text", content: answer }];
}
