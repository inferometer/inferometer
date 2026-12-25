package adapters

import (
	"fmt"
	"io"
)

// Limits on one streamed reply. The endpoint may be anything, so nothing it sends may use up the client's memory.
const (
	maxStreamBytes = 256 << 20 // all bytes of one reply; a real one is a few megabytes even with logprobs
	maxToolCalls   = 128       // parallel tool calls in one reply
)

// maxChunks is the most content chunks accepted for a reply of at most maxTokens tokens. An engine may split a token
// over a few chunks, but one that is still sending far past the limit does not stop by itself.
func maxChunks(maxTokens int) int {
	if maxTokens <= 0 {
		return 1 << 20
	}
	return 8*maxTokens + 1024
}

func checkChunks(n, maxTokens int) error {
	if n > maxChunks(maxTokens) {
		return fmt.Errorf("the engine sent %d chunks for a reply of at most %d tokens and did not stop", n, maxTokens)
	}
	return nil
}

// limitStream reads r and fails, instead of ending quietly like io.LimitReader, once more than limit bytes arrived.
func limitStream(r io.Reader, limit int64) io.Reader {
	return &streamLimit{r: r, left: limit, limit: limit}
}

type streamLimit struct {
	r           io.Reader
	left, limit int64
}

func (s *streamLimit) Read(p []byte) (int, error) {
	if s.left <= 0 {
		return 0, fmt.Errorf("the engine sent more than %d MB for one reply", s.limit>>20)
	}
	if int64(len(p)) > s.left {
		p = p[:s.left]
	}
	n, err := s.r.Read(p)
	s.left -= int64(n)
	return n, err
}
