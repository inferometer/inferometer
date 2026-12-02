package kld

import "strings"

// IsFile reports whether p is a file pack (keyed by one quantized file's sha256).
func (p *Pack) IsFile() bool { return p != nil && p.Kind == "file" }

// SelectPack picks the pack to score against. A file pack whose file_sha256 equals fileSHA256 (the local
// model file's hash) wins, because it isolates pure engine error; that exact hash is the strongest
// identity. Otherwise the base pack is used, and file packs for a different known file are ignored.
//
// When the hash is unknown (e.g. the manifest selected a file pack by its alias), a sole file candidate
// is still usable: it is the pack the caller explicitly chose. Two file candidates without a hash stay
// unresolved instead of letting their order decide. Returns nil when nothing applies.
func SelectPack(packs []*Pack, fileSHA256 string) *Pack {
	var base, file *Pack
	files := 0
	for _, p := range packs {
		switch {
		case p == nil:
		case p.IsFile():
			files++
			file = p
			if fileSHA256 != "" && strings.EqualFold(p.FileSHA256, fileSHA256) {
				return p
			}
		case base == nil:
			base = p
		}
	}
	if base != nil {
		return base
	}
	if fileSHA256 == "" && files == 1 {
		return file // an explicitly selected file pack whose hash the run could not report
	}
	return nil
}
