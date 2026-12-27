package gguf

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"io"
	"os"
)

// The fast fingerprint of a model (BENCHMARK_SPEC §2.3). Any change of these values needs a new name.
const (
	fingerprintName = "gguf1"
	sampleBlocks    = 64
	sampleBytes     = 64 << 10
)

// Fingerprint identifies a GGUF model without reading all of it: it hashes the size and the whole header of every file, and 64 blocks of
// 64 KiB spread evenly over the tensor data. paths are the files of the model in order.
func Fingerprint(ctx context.Context, paths []string) (string, error) {
	if len(paths) == 0 {
		return "", errors.New("no files")
	}
	h := sha256.New()
	h.Write([]byte("inferometer-" + fingerprintName + "\n"))
	number := func(n int64) { _ = binary.Write(h, binary.LittleEndian, n) }
	var data []part
	var total int64
	for _, p := range paths {
		f, err := os.Open(p)
		if err != nil {
			return "", err
		}
		defer f.Close()
		st, err := f.Stat()
		if err != nil {
			return "", err
		}
		m, err := readHeader(f, st.Size())
		if err != nil {
			return "", err
		}
		number(st.Size())
		number(m.DataOffset)
		if _, err := io.Copy(h, io.NewSectionReader(f, 0, m.DataOffset)); err != nil {
			return "", err
		}
		data = append(data, part{io.NewSectionReader(f, m.DataOffset, st.Size()-m.DataOffset), total})
		total += st.Size() - m.DataOffset
	}
	block := func(off, n int64) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		for _, d := range data {
			from, to := max(off, d.start), min(off+n, d.start+d.Size())
			if from >= to {
				continue
			}
			if got, err := io.Copy(h, io.NewSectionReader(d, from-d.start, to-from)); err != nil {
				return err
			} else if got != to-from {
				return io.ErrUnexpectedEOF
			}
		}
		return nil
	}
	if total <= sampleBlocks*sampleBytes {
		if err := block(0, total); err != nil {
			return "", err
		}
	} else {
		for k := range int64(sampleBlocks) {
			if err := block(k*(total-sampleBytes)/(sampleBlocks-1), sampleBytes); err != nil {
				return "", err
			}
		}
	}
	return fingerprintName + ":" + hex.EncodeToString(h.Sum(nil)), nil
}

// part is the tensor data of one file; start is where it begins in the data of all files put together.
type part struct {
	*io.SectionReader
	start int64
}
