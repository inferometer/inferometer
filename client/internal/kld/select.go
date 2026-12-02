package kld

import "strings"

// IsFile reports whether p is a file pack (keyed by one quantized file's sha256).
func (p *Pack) IsFile() bool { return p != nil && p.Kind == "file" }

// SelectPack picks the pack to score against. A file pack is scored only when its file_sha256 equals the
// local model file's hash: that exact hash is the strongest identity and isolates pure engine error. An
// alias is only a basename (two quantizers or a re-upload can publish the same name), so an alias-matched
// file pack without a hash is not scored; the base pack is used instead, or there is no reference.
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
