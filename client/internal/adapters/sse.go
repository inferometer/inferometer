package adapters

import (
	"bufio"
	"io"
	"strings"
)

// sseEvent is one dispatched Server-Sent Event.
type sseEvent struct {
	Event string
	Data  string // multiple data: lines joined with "\n"
}

// readSSE parses a text/event-stream body and calls fn for each event that carries data.
// It tolerates CRLF / LF / lone CR line endings, comment lines (": ..."), a missing space after
// the colon, multi-line data, arbitrary partial reads, very long lines, and a final event that is
// not terminated by a blank line. fn returning stop=true ends parsing early (used for [DONE]).
func readSSE(r io.Reader, fn func(ev sseEvent) (stop bool, err error)) error {
	br := bufio.NewReaderSize(r, 64<<10)
	var cur sseEvent
	var data []string
	have := false
	dispatch := func() (bool, error) {
		defer func() { cur = sseEvent{}; data = data[:0]; have = false }()
		if !have {
			return false, nil
		}
		cur.Data = strings.Join(data, "\n")
		return fn(cur)
	}
	for {
		line, rerr := readLine(br)
		if line == "" && rerr != nil {
			if rerr == io.EOF {
				_, err := dispatch()
				return err
			}
			return rerr
		}
		if line == "" {
			if stop, err := dispatch(); stop || err != nil {
				return err
			}
		} else if line[0] != ':' {
			field, value, _ := strings.Cut(line, ":")
			value = strings.TrimPrefix(value, " ")
			switch field {
			case "data":
				data = append(data, value)
				have = true
			case "event":
				cur.Event = value
			}
		}
		if rerr != nil {
			if rerr == io.EOF {
				_, err := dispatch()
				return err
			}
			return rerr
		}
	}
}

// readLine reads up to \n, \r\n or a lone \r (a lone \r at the buffer end is accepted as terminator).
func readLine(br *bufio.Reader) (string, error) {
	var sb strings.Builder
	for {
		b, err := br.ReadByte()
		if err != nil {
			return sb.String(), err
		}
		switch b {
		case '\n':
			return sb.String(), nil
		case '\r':
			if nb, perr := br.Peek(1); perr == nil && nb[0] == '\n' {
				_, _ = br.ReadByte()
			}
			return sb.String(), nil
		}
		sb.WriteByte(b)
	}
}
