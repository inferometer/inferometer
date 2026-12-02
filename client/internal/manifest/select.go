package manifest

import "strings"

// SelectRefPack finds the signed manifest's reference pack for a run's model identity. It is used by
// `run`/`compare` to set phases.ReferencePack/ReferenceFilePack without a user flag; an explicit
// --reference-pack still wins.
//
// An exact weight-file sha256 (fileSHA256, optional) is the strongest identity: it selects the kind=file
// entry whose base model is file:<sha256>. Otherwise an exact base-model match wins over an alias, so a
// base-model run keeps the base pack even if a file pack also published the same spelling. An alias
// selects a pack only when exactly one usable entry claims it; a collision stays unresolved instead of
// depending on manifest order. Matching is exact after normalization; a prefix is never a match.
func SelectRefPack(m *Manifest, baseModel string, fileSHA256 ...string) (RefPack, bool) {
	if m == nil {
		return RefPack{}, false
	}
	want := NormalizeBaseModel(baseModel)
	wantHash := ""
	if len(fileSHA256) > 0 {
		wantHash = normalizeFileSHA(fileSHA256[0])
	}
	if want == "" && wantHash == "" {
		return RefPack{}, false
	}

	// Never select an entry without a signed/pinned pack URL. When the run's file hash is known, drop
	// file packs for another file: a name match must not override the exact identity.
	eligible := func(rp RefPack) bool {
		if rp.BaseModel == "" || rp.URL == "" || len(rp.SHA256) != 64 {
			return false
		}
		if wantHash != "" {
			if h, ok := refPackFileSHA(rp); ok && h != wantHash {
				return false
			}
		}
		return true
	}

	if wantHash != "" {
		rp, n := uniqueMatch(m.RefPacks, func(rp RefPack) bool {
			h, ok := refPackFileSHA(rp)
			return ok && eligible(rp) && h == wantHash
		})
		switch n {
		case 1:
			return rp, true
		case 0:
			// No pack for this file: fall back to the run's model spelling.
		default:
			return RefPack{}, false // two entries claim one file hash: ambiguous, not manifest order
		}
	}

	if want == "" {
		return RefPack{}, false
	}
	// A base_model is authoritative: it wins over every alias, including one published by another entry.
	if rp, n := uniqueMatch(m.RefPacks, func(rp RefPack) bool {
		return eligible(rp) && NormalizeBaseModel(rp.BaseModel) == want
	}); n == 1 {
		return rp, true
	} else if n > 1 {
		return RefPack{}, false
	}
	if rp, n := uniqueMatch(m.RefPacks, func(rp RefPack) bool {
		if !eligible(rp) {
			return false
		}
		for _, alias := range rp.Aliases {
			if NormalizeBaseModel(alias) == want {
				return true
			}
		}
		return false
	}); n == 1 {
		return rp, true
	}
	return RefPack{}, false
}

// uniqueMatch returns the only entry matching match, and how many entries matched. Callers must treat
// n > 1 as unresolved: a manifest-order tie-break would make the result depend on the publisher.
func uniqueMatch(packs []RefPack, match func(RefPack) bool) (RefPack, int) {
	var got RefPack
	n := 0
	for _, rp := range packs {
		if match(rp) {
			got = rp
			n++
		}
	}
	return got, n
}

// IsFileRefPack reports whether rp is a kind=file pack keyed by its file's sha256. The server publishes
// those with base_model "file:<sha256>" (manifestgen); base packs keep the model's slug.
func IsFileRefPack(rp RefPack) bool {
	_, ok := refPackFileSHA(rp)
	return ok
}

// refPackFileSHA returns the file sha256 of a kind=file entry, or ok=false for a base entry.
func refPackFileSHA(rp RefPack) (string, bool) {
	s := strings.TrimSpace(strings.ToLower(rp.BaseModel))
	if !strings.HasPrefix(s, "file:") {
		return "", false
	}
	h := normalizeFileSHA(s)
	return h, h != ""
}

// normalizeFileSHA accepts a bare or "file:"-prefixed 64-hex file sha256 and returns it lower-case.
// Anything else is not a file identity, so it never participates in exact-hash selection.
func normalizeFileSHA(s string) string {
	s = strings.TrimSpace(strings.ToLower(s))
	s = strings.TrimPrefix(s, "file:")
	if len(s) != 64 || !isHex(s) {
		return ""
	}
	return s
}

func isHex(s string) bool {
	for _, r := range s {
		if (r < '0' || r > '9') && (r < 'a' || r > 'f') {
			return false
		}
	}
	return true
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
