package kld

import (
	"strings"
	"unicode/utf8"
)

const alignWindow = 8

// AlignContinuation maps reference positions to test token indexes by string.
//
// test is the engine's token list for the scored text (prompt + reference continuation); promptBytes
// is the byte length of the oracle prompt, which marks where the continuation starts. refPieces are the
// reference pieces (their concatenation is the continuation text). The result has one entry per
// reference position: the index into test, or -1 when tokenization diverges there (merged/split
// tokens, partial-UTF-8 tokens) or the test token carries no distribution.
//
// A reference token matches when a test token starts at exactly the same byte offset and has the same
// (normalized) string. After a desync (e.g. a partial-UTF-8 token whose engine string width differs from
// the reference piece) a bounded forward window (8 tokens) re-syncs on a token plus its successor
// agreeing. Unmatched positions are skipped, never guessed.
func AlignContinuation(test []string, promptBytes int, refPieces []string) []int {
	out := make([]int, len(refPieces))
	for i := range out {
		out[i] = -1
	}
	norm := make([]string, len(test))
	start := make([]int, len(test))
	off := 0
	for i, t := range test {
		norm[i] = NormTok(t)
		start[i] = off
		off += len(t)
	}
	byStart := make(map[int]int, len(test))
	for i, s := range start {
		if s >= promptBytes {
			if _, dup := byStart[s]; !dup {
				byStart[s] = i
			}
		}
	}
	ptr := 0
	roff := promptBytes
	for j, piece := range refPieces {
		np := NormTok(piece)
		clean := piece != "" && !strings.ContainsRune(piece, utf8.RuneError)
		cand := -1
		if clean {
			if k, ok := byStart[roff]; ok && k >= ptr && norm[k] == np {
				cand = k
			} else {
				for k := ptr; k < len(test) && k < ptr+alignWindow; k++ {
					if start[k] < promptBytes || norm[k] != np {
						continue
					}
					if j+1 < len(refPieces) && k+1 < len(test) && norm[k+1] != NormTok(refPieces[j+1]) {
						continue
					}
					cand = k
					break
				}
			}
		}
		if cand >= 0 {
			out[j] = cand
			ptr = cand + 1
		}
		roff += len(piece)
	}
	return out
}
