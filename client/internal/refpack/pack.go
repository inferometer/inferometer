package refpack

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/klauspost/compress/zstd"

	"github.com/inferometer/inferometer/client/internal/kld"
	"github.com/inferometer/inferometer/suite/oracle"
)

// Provenance describes the machine and tool that produced a pack. It holds no paths, hostnames or user names.
type Provenance struct {
	CPUModel      string            `json:"cpu_model"`
	ISA           []string          `json:"isa,omitempty"`
	Threads       int               `json:"threads"`
	OS            string            `json:"os"`
	Arch          string            `json:"arch"`
	ClientVersion string            `json:"client_version"`
	Device        string            `json:"device"` // cpu | cuda
	GPUs          []string          `json:"gpus,omitempty"`
	WeightFiles   map[string]string `json:"weight_files,omitempty"` // official repo file name -> sha256 (base packs)
}

// FilePack is the kind=file pack: kld.Pack plus informational fields (add-only per FORMAT.md).
type FilePack struct {
	kld.Pack
	ReferenceEngineVersion string         `json:"reference_engine_version,omitempty"`
	Build                  map[string]any `json:"build,omitempty"`
	Provenance             Provenance     `json:"provenance"`
}

// FileOptions configure BuildFilePack.
type FileOptions struct {
	Slug       string // model slug (file base name without extension)
	FileSHA256 string
	EngineVer  string // llama.cpp release pin
	Prov       Provenance
	Complete   Completer
	Log        func(string)
	Now        func() time.Time
}

// FileRequest returns the /completion request for an oracle prompt (greedy, 128 tokens, top-20 raw logprobs).
func FileRequest(prompt string) CompletionRequest {
	return CompletionRequest{Prompt: prompt, NPredict: oracle.MaxTokens, Temperature: 0, TopK: 1, TopP: 1,
		Seed: oracle.Seed, NProbs: 20, PostSamplingProbs: false, CachePrompt: false}
}

// BuildFilePack runs the 24 oracle raw prompts through o.Complete and assembles a kind=file pack.
func BuildFilePack(ctx context.Context, o FileOptions) (*FilePack, error) {
	now := time.Now
	if o.Now != nil {
		now = o.Now
	}
	p := &FilePack{}
	p.FormatVersion = kld.FormatVersion
	p.Pack.Pack = "file:" + strings.ToLower(o.FileSHA256) + "@1"
	p.Kind, p.FileSHA256 = KindFile, strings.ToLower(o.FileSHA256)
	p.BaseModel = kld.BaseModel{Slug: o.Slug, DType: "file"}
	p.ReferenceEngine = "llamacpp-cpu"
	p.ReferenceEngineVersion = o.EngineVer
	p.SuiteMajor = 1
	p.CreatedAt = now().UTC().Format(time.RFC3339)
	tok := p.FileSHA256
	if len(tok) > 16 {
		tok = tok[:16]
	}
	p.TokenizerID = "gguf:" + tok
	p.TopK, p.MaxNewTokens = 20, oracle.MaxTokens
	p.Build = map[string]any{"threads": o.Prov.Threads, "device": "cpu", "ngl": 0, "cache_type": "f32",
		"logprobs": "llama-server completion endpoint n_probs=20 post_sampling_probs=false"}
	p.Provenance = o.Prov
	for i, op := range oracle.Prompts() {
		if o.Log != nil {
			o.Log(fmt.Sprintf("prompt %d/24 (%s)", i+1, op.ID))
		}
		resp, err := o.Complete(ctx, FileRequest(op.Raw))
		if err != nil {
			return nil, fmt.Errorf("prompt %s: %w", op.ID, err)
		}
		pos, err := ConvertPositions(resp, 20)
		if err != nil {
			return nil, fmt.Errorf("prompt %s: %w", op.ID, err)
		}
		var text strings.Builder
		for _, x := range pos {
			text.WriteString(x.T)
		}
		sum := sha256.Sum256([]byte(op.Raw))
		p.Prompts = append(p.Prompts, kld.PackPrompt{ID: op.ID, PromptSHA256: hex.EncodeToString(sum[:]), Text: text.String(), Positions: pos})
	}
	p.ContentSHA256 = p.Pack.ContentHash()
	return p, nil
}

// Encode returns the zstd-compressed JSON of v (a *FilePack or a generic map).
func Encode(v any) ([]byte, error) {
	j, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	return zstdBytes(j)
}

func zstdBytes(j []byte) ([]byte, error) {
	var buf bytes.Buffer
	w, err := zstd.NewWriter(&buf)
	if err != nil {
		return nil, err
	}
	if _, err := w.Write(j); err != nil {
		return nil, err
	}
	if err := w.Close(); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// SHA256Hex of b.
func SHA256Hex(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

func DecodeRaw(b []byte) ([]byte, error) {
	if len(b) >= 4 && bytes.Equal(b[:4], []byte{0x28, 0xb5, 0x2f, 0xfd}) {
		d, err := zstd.NewReader(nil)
		if err != nil {
			return nil, err
		}
		defer d.Close()
		return d.DecodeAll(b, nil)
	}
	return b, nil
}
