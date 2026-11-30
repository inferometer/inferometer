package refpack

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/inferometer/inferometer/client/internal/install"
	"github.com/inferometer/inferometer/schema"
)

// UPLOAD CONTRACT (client <-> server; the server implements the same contract in parallel)
//
//	POST {server}/v1/refpacks
//	Content-Type: application/zstd
//	X-Inferometer-Install: <install id>        (advisory only; see client/internal/install)
//	X-Inferometer-Pubkey: <base64 install key> (identity for consensus; see client/internal/install)
//	X-Inferometer-Signature: <base64 signature> (over schema.RefpackSigningMessage(body))
//	body: the pack file bytes exactly as written to disk (zstd-compressed JSON, refpacks/FORMAT.md v1)
//
//	201 Created  {"candidate_id": "...", "status": "candidate", "consensus": {"n_agreeing": 1, "needed": 3}}
//	4xx/5xx      {"error": "message"} (any body is shown truncated)
//
// The server judges the pack as a *candidate*; it becomes authoritative only after independent builds agree
// (BENCHMARK_SPEC §7.4). Packs never contain model weights, paths or host names (see CheckPrivacy).
const (
	UploadPath     = "/v1/refpacks"
	ContentType    = "application/zstd"
	InstallHeader  = "X-Inferometer-Install"
	maxUploadBytes = 64 << 20
)

// Consensus is the agreement progress reported by the server.
type Consensus struct {
	NAgreeing int `json:"n_agreeing"`
	Needed    int `json:"needed"`
}

// UploadResponse is the 201 body of POST /v1/refpacks.
type UploadResponse struct {
	CandidateID string    `json:"candidate_id"`
	Status      string    `json:"status"`
	Consensus   Consensus `json:"consensus"`
}

// Upload posts packBytes as a candidate. hc may be nil.
func Upload(ctx context.Context, hc *http.Client, server, installID string, packBytes []byte) (*UploadResponse, error) {
	if server == "" {
		return nil, errors.New("upload is disabled: no server configured (pass --server URL or set INFEROMETER_SERVER)")
	}
	if len(packBytes) == 0 || len(packBytes) > maxUploadBytes {
		return nil, fmt.Errorf("pack size %d bytes is outside 1..%d", len(packBytes), maxUploadBytes)
	}
	if hc == nil {
		hc = &http.Client{Timeout: 5 * time.Minute}
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(server, "/")+UploadPath, bytes.NewReader(packBytes))
	if err != nil {
		return nil, err
	}
	// The install id header is advisory provenance only. Consensus binds identity to the verified
	// install key so one client cannot manufacture several "machines" by rotating the header.
	pub, err := install.PublicKey()
	if err != nil {
		return nil, fmt.Errorf("install identity: %w", err)
	}
	sig, err := install.Sign(schema.RefpackSigningMessage(packBytes))
	if err != nil {
		return nil, fmt.Errorf("signing pack: %w", err)
	}
	req.Header.Set("Content-Type", ContentType)
	req.Header.Set(InstallHeader, installID)
	req.Header.Set(schema.HeaderPubkey, pub)
	req.Header.Set(schema.HeaderSignature, sig)
	resp, err := hc.Do(req)
	if err != nil {
		return nil, fmt.Errorf("upload: %w", err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode != http.StatusCreated {
		return nil, fmt.Errorf("server returned %d: %.300s", resp.StatusCode, strings.TrimSpace(string(body)))
	}
	var out UploadResponse
	if err := json.Unmarshal(body, &out); err != nil {
		return nil, fmt.Errorf("upload: bad response: %w", err)
	}
	return &out, nil
}
