package refpack

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
)

// WeightHashes returns sha256 of every weight-ish file (*.safetensors and the index json) under dir, keyed by
// file name only (no paths).
func WeightHashes(ctx context.Context, dir string, progress func(name string, done, total int64)) (map[string]string, error) {
	out := map[string]string{}
	ents, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	for _, e := range ents {
		n := e.Name()
		// Only actual weight shards. The .safetensors.index.json is repo metadata, not an LFS weight file,
		// and the server's VerifyWeights rejects any name that is not an official LFS file.
		if e.IsDir() || !strings.HasSuffix(n, ".safetensors") {
			continue
		}
		name := n
		h, err := SHA256File(ctx, filepath.Join(dir, n), func(d, t int64) {
			if progress != nil {
				progress(name, d, t)
			}
		})
		if err != nil {
			return nil, err
		}
		out[n] = h
	}
	return out, nil
}

// AnnotateBase rewrites a freshly built base pack: removes local paths (hf_repo/tokenizer_id), records the HF
// revision, the weight file digests (never the weights) and provenance. Returns the new file bytes.
func AnnotateBase(packBytes []byte, repo, revision string, weights map[string]string, prov Provenance) ([]byte, error) {
	raw, err := DecodeRaw(packBytes)
	if err != nil {
		return nil, err
	}
	var m map[string]any
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if err := dec.Decode(&m); err != nil {
		return nil, err
	}
	bm, _ := m["base_model"].(map[string]any)
	if bm == nil {
		bm = map[string]any{}
	}
	if repo != "" {
		bm["hf_repo"] = repo
		m["tokenizer_id"] = repo
	} else {
		if s, _ := bm["hf_repo"].(string); looksLikePath(s) {
			bm["hf_repo"] = ""
		}
		if s, _ := m["tokenizer_id"].(string); looksLikePath(s) {
			m["tokenizer_id"] = ""
		}
	}
	if revision != "" {
		bm["hf_revision"] = revision
	}
	if len(weights) > 0 {
		bm["weight_sha256"] = weights
		// The server's VerifyWeights reads provenance.weight_files; keep base_model.weight_sha256 too.
		prov.WeightFiles = weights
	}
	m["base_model"] = bm
	m["provenance"] = prov
	j, err := json.Marshal(m)
	if err != nil {
		return nil, err
	}
	return zstdBytes(j)
}

func looksLikePath(s string) bool {
	return strings.HasPrefix(s, "/") || strings.HasPrefix(s, ".") || strings.Contains(s, `\`) || (len(s) > 1 && s[1] == ':') || strings.HasPrefix(s, "~")
}
