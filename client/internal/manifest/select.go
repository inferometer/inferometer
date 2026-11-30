package manifest

import "strings"

// SelectRefPack finds the signed manifest's reference pack for a base model. It is used by `run`/`compare`
// to set phases.ReferencePack without a user flag; an explicit --reference-pack still wins.
//
// Matching is deliberately conservative: an exact normalized slug wins, then a pack whose slug starts
// with the base model followed by '-' and a quant/format suffix (e.g. qwen3-8b -> qwen3-8b-Q8_0).
func SelectRefPack(m *Manifest, baseModel string) (RefPack, bool) {
	if m == nil || baseModel == "" {
		return RefPack{}, false
	}
	want := NormalizeBaseModel(baseModel)
	if want == "" {
		return RefPack{}, false
	}
	var prefix RefPack
	for _, rp := range m.RefPacks {
		if rp.BaseModel == "" || rp.URL == "" || len(rp.SHA256) != 64 {
			continue // never select an unusable/unsigned-pinned entry
		}
		got := NormalizeBaseModel(rp.BaseModel)
		if got == want {
			return rp, true
		}
		if prefix.ID == "" && strings.HasPrefix(got, want+"-") {
			prefix = rp
		}
	}
	return prefix, prefix.ID != ""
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
