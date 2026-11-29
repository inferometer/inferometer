package kld

import "strings"

// IsFile reports whether p is a file pack (keyed by one quantized file's sha256).
func (p *Pack) IsFile() bool { return p != nil && p.Kind == "file" }

// SelectPack picks the pack to score against: a file pack whose file_sha256 equals fileSHA256 (the local
// model file's hash) wins, because it isolates pure engine error; otherwise the base pack. Nil entries and
// file packs for other files are ignored. Returns nil when nothing applies.
func SelectPack(packs []*Pack, fileSHA256 string) *Pack {
	var base *Pack
	for _, p := range packs {
		switch {
		case p == nil:
		case p.IsFile():
			if fileSHA256 != "" && strings.EqualFold(p.FileSHA256, fileSHA256) {
				return p
			}
		case base == nil:
			base = p
		}
	}
	return base
}
