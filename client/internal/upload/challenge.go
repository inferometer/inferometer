package upload

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/inferometer/inferometer/schema"
)

// Challenge is a server-issued nonce + seed (POST /v1/challenges).
type Challenge struct {
	Challenge string    `json:"challenge"`
	Seed      uint64    `json:"seed"`
	ExpiresAt time.Time `json:"expires_at"`
}

// ID is the public id recorded in run.json.
func (c Challenge) ID() string { return schema.ChallengeID(c.Challenge) }

// FetchChallenge asks the server for a challenge. Callers fail soft: any error means "unchallenged".
func FetchChallenge(ctx context.Context, hc *http.Client, server string) (*Challenge, error) {
	server = strings.TrimRight(strings.TrimSpace(server), "/")
	if server == "" {
		return nil, ErrDisabled
	}
	if hc == nil {
		hc = &http.Client{Timeout: 10 * time.Second}
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, server+"/v1/challenges", nil)
	if err != nil {
		return nil, err
	}
	resp, err := hc.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusCreated {
		return nil, readAPIError(resp)
	}
	defer resp.Body.Close()
	var ch Challenge
	if err := json.NewDecoder(io.LimitReader(resp.Body, 64<<10)).Decode(&ch); err != nil {
		return nil, fmt.Errorf("decoding challenge: %w", err)
	}
	if ch.Challenge == "" || ch.Seed > schema.MaxChallengeSeed {
		return nil, errors.New("server returned an invalid challenge")
	}
	return &ch, nil
}

// SidecarPath is where the challenge token is kept next to run.json so a later
// `inferometer upload` can use it (the token itself is not part of run.json).
func SidecarPath(runPath string) string {
	return strings.TrimSuffix(runPath, ".json") + ".challenge.json"
}

// SaveChallenge writes the sidecar (0600).
func SaveChallenge(runPath string, ch *Challenge) error {
	b, err := json.Marshal(ch)
	if err != nil {
		return err
	}
	return os.WriteFile(SidecarPath(runPath), b, 0o600)
}

// LoadChallenge reads the sidecar; it returns nil when absent, unreadable or expired.
func LoadChallenge(runPath string, now time.Time) *Challenge {
	b, err := os.ReadFile(SidecarPath(runPath))
	if err != nil {
		return nil
	}
	var ch Challenge
	if json.Unmarshal(b, &ch) != nil || ch.Challenge == "" || !ch.ExpiresAt.After(now) {
		return nil
	}
	return &ch
}
