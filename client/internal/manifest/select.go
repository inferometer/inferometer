package manifest

import "strings"

// SelectRefPack finds the signed manifest's reference pack for a base model. It is used by `run`/`compare`
// to set phases.ReferencePack without a user flag; an explicit --reference-pack still wins.
//
// Matching is exact after normalization, or against an explicit alias published in the entry. A prefix
// is deliberately not a match: `qwen3-8b` must not score against `qwen3-8b-base` or `qwen3-8b-instruct`
// (different weights), and a quantized file pack needs its own entry/alias.
func SelectRefPack(m *Manifest, baseModel string) (RefPack, bool) {
	if m == nil || baseModel == "" {
		return RefPack{}, false
	}
	want := NormalizeBaseModel(baseModel)
	if want == "" {
		return RefPack{}, false
	}
	for _, rp := range m.RefPacks {
		if rp.BaseModel == "" || rp.URL == "" || len(rp.SHA256) != 64 {
			continue // never select an unusable/unsigned-pinned entry
		}
		if NormalizeBaseModel(rp.BaseModel) == want {
			return rp, true
		}
		for _, alias := range rp.Aliases {
			if NormalizeBaseModel(alias) == want {
				return rp, true
			}
		}
	}
	return RefPack{}, false
}

// NormalizeBaseModel lowercases a model slug for comparison, turning separators into '-'. It never
// guesses a model: it only makes spelling/quant suffix differences comparable.
func NormalizeBaseModel(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	var b strings.Builder
	lastDash := false
	for _, r := range s {
		switch {
		case r >= 'a' && r <= 'z', r >= '0' && r <= '9':
			b.WriteRune(r)
			lastDash = false
		case r == '-' || r == '_' || r == ' ' || r == '/':
			if b.Len() > 0 && !lastDash {
				b.WriteByte('-')
				lastDash = true
			}
		}
	}
	return strings.Trim(b.String(), "-")
}
