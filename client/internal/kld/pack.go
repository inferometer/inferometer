// Package kld scores an engine against a reference pack (docs/BENCHMARK_SPEC.md §7.2): teacher-forced
// truncated KL(ref || test), top-1 agreement and reference-in-top-5, with string-based token alignment.
// The pack format is specified in refpacks/FORMAT.md.
package kld

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/klauspost/compress/zstd"
)

// FormatVersion is the only pack format version this package understands.
const FormatVersion = 1

const maxPackBytes = 256 << 20

// TopEntry is one {token string, logprob} pair; serialized as the JSON array ["tok", lp].
type TopEntry struct {
	T  string
	LP float64
}

func (e *TopEntry) UnmarshalJSON(b []byte) error {
	var a [2]json.RawMessage
	if err := json.Unmarshal(b, &a); err != nil {
		return err
	}
	if err := json.Unmarshal(a[0], &e.T); err != nil {
		return err
	}
	return json.Unmarshal(a[1], &e.LP)
}

func (e TopEntry) MarshalJSON() ([]byte, error) { return json.Marshal([]any{e.T, e.LP}) }

// PackPos is one reference continuation position: the greedy token and the top-k at that position.
type PackPos struct {
	ID  int        `json:"id"`  // token id
	T   string     `json:"t"`   // incremental decoded piece; concatenation over positions == Text
	Top []TopEntry `json:"top"` // sorted by logprob descending
}

// PackPrompt is the reference continuation of one oracle raw prompt.
type PackPrompt struct {
	ID           string    `json:"id"`
	PromptSHA256 string    `json:"prompt_sha256"` // sha256 of the oracle raw prompt text (UTF-8)
	Text         string    `json:"text"`          // decoded continuation
	Positions    []PackPos `json:"positions"`
}

type BaseModel struct {
	Slug       string `json:"slug"`
	HFRepo     string `json:"hf_repo"`
	HFRevision string `json:"hf_revision"`
	DType      string `json:"dtype"`
}

// Pack is the decoded reference pack.
type Pack struct {
	FormatVersion       int          `json:"format_version"`
	Pack                string       `json:"pack"`                  // "<slug>@<n>" (base) or "file:<sha256>@<n>" (file)
	Kind                string       `json:"kind,omitempty"`        // "base" (default) | "file"
	FileSHA256          string       `json:"file_sha256,omitempty"` // kind=file: sha256 of the quantized file
	BaseModel           BaseModel    `json:"base_model"`
	ReferenceEngine     string       `json:"reference_engine"`
	TransformersVersion string       `json:"transformers_version"`
	TorchVersion        string       `json:"torch_version"`
	SuiteMajor          int          `json:"suite_major"`
	CreatedAt           string       `json:"created_at"`
	TokenizerID         string       `json:"tokenizer_id"`
	TopK                int          `json:"top_k"`
	MaxNewTokens        int          `json:"max_new_tokens"`
	ContentSHA256       string       `json:"content_sha256"`
	Prompts             []PackPrompt `json:"prompts"`
}

// ByID returns the reference for an oracle prompt id.
func (p *Pack) ByID(id string) (*PackPrompt, bool) {
	for i := range p.Prompts {
		if p.Prompts[i].ID == id {
			return &p.Prompts[i], true
		}
	}
	return nil, false
}

// ContentHash is sha256 over, per prompt in file order: id, NUL, then for each position
// decimal(token id), NUL, piece, NUL; and a "\n" after each prompt. (Logprobs are not hashed because
// float formatting differs between languages; the file-level sha256 in the manifest covers them.)
func (p *Pack) ContentHash() string {
	h := sha256.New()
	for _, pp := range p.Prompts {
		h.Write([]byte(pp.ID))
		h.Write([]byte{0})
		for _, pos := range pp.Positions {
			h.Write([]byte(strconv.Itoa(pos.ID)))
			h.Write([]byte{0})
			h.Write([]byte(pos.T))
			h.Write([]byte{0})
		}
		h.Write([]byte{'\n'})
	}
	return hex.EncodeToString(h.Sum(nil))
}

// Decode parses a pack from zstd-compressed (or plain) JSON and verifies version and content hash.
func Decode(data []byte) (*Pack, error) {
	if len(data) >= 4 && bytes.Equal(data[:4], []byte{0x28, 0xb5, 0x2f, 0xfd}) {
		dec, err := zstd.NewReader(nil, zstd.WithDecoderMaxMemory(maxPackBytes))
		if err != nil {
			return nil, err
		}
		defer dec.Close()
		data, err = dec.DecodeAll(data, nil)
		if err != nil {
			return nil, fmt.Errorf("zstd: %w", err)
		}
	}
	var p Pack
	if err := json.Unmarshal(data, &p); err != nil {
		return nil, fmt.Errorf("pack json: %w", err)
	}
	if p.FormatVersion != FormatVersion {
		return nil, fmt.Errorf("unsupported pack format_version %d (want %d)", p.FormatVersion, FormatVersion)
	}
	if p.ContentSHA256 != "" && p.ContentSHA256 != p.ContentHash() {
		return nil, errors.New("pack content_sha256 mismatch (corrupt pack)")
	}
	return &p, nil
}

// Load reads a pack from a local path or an http(s) URL. URL downloads are cached in cacheDir
// (skipped when empty). If expectSHA (hex sha256 of the file bytes, as listed in the manifest) is
// non-empty it is verified for downloads and local files alike.
func Load(ctx context.Context, ref, cacheDir, expectSHA string) (*Pack, error) {
	var data []byte
	if strings.HasPrefix(ref, "http://") || strings.HasPrefix(ref, "https://") {
		var cpath string
		if cacheDir != "" {
			k := sha256.Sum256([]byte(ref))
			cpath = filepath.Join(cacheDir, hex.EncodeToString(k[:8])+"-"+filepath.Base(strings.SplitN(ref, "?", 2)[0]))
			if b, err := os.ReadFile(cpath); err == nil && shaOK(b, expectSHA) {
				return Decode(b)
			}
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, ref, nil)
		if err != nil {
			return nil, err
		}
		cl := &http.Client{Timeout: 5 * time.Minute}
		resp, err := cl.Do(req)
		if err != nil {
			return nil, fmt.Errorf("download pack: %w", err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			return nil, fmt.Errorf("download pack: HTTP %d", resp.StatusCode)
		}
		data, err = io.ReadAll(io.LimitReader(resp.Body, maxPackBytes+1))
		if err != nil {
			return nil, fmt.Errorf("download pack: %w", err)
		}
		if len(data) > maxPackBytes {
			return nil, errors.New("pack too large")
		}
		if !shaOK(data, expectSHA) {
			return nil, errors.New("pack sha256 mismatch")
		}
		if cpath != "" {
			if os.MkdirAll(cacheDir, 0o755) == nil {
				_ = os.WriteFile(cpath, data, 0o644)
			}
		}
	} else {
		var err error
		if data, err = os.ReadFile(ref); err != nil {
			return nil, err
		}
		if !shaOK(data, expectSHA) {
			return nil, errors.New("pack sha256 mismatch")
		}
	}
	return Decode(data)
}

func shaOK(b []byte, want string) bool {
	if want == "" {
		return true
	}
	s := sha256.Sum256(b)
	return strings.EqualFold(hex.EncodeToString(s[:]), want)
}
