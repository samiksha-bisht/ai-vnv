// Turn ENUM_STYLE tokens into readable text: "READY_WITH_MONITORING" -> "Ready with monitoring".
export function humanize(s) {
  if (typeof s !== 'string') return s;
  const t = s.trim();
  if (/^[A-Z0-9]+(?:_[A-Z0-9]+)+$/.test(t)) {
    const words = t.toLowerCase().replace(/_/g, ' ');
    return words.charAt(0).toUpperCase() + words.slice(1);
  }
  return s;
}

export function humanizeText(s) {
  return String(s == null ? '' : s).replace(/\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b/g,
    (m) => m.toLowerCase().replace(/_/g, ' '));
}
