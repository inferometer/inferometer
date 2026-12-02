// Package install persists the per-install random id and the claim tokens of past uploads.
// The file lives in the OS config dir (inferometer/install.json, mode 0600).
package install

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/google/uuid"
)

// ConfigDir returns the base config dir. Tests override it.
var ConfigDir = os.UserConfigDir

// Upload records one past upload so it can be deleted later.
type Upload struct {
	ID         string    `json:"id"`
	ClaimToken string    `json:"claim_token"`
	URL        string    `json:"url"`
	Server     string    `json:"server,omitempty"`
	UploadedAt time.Time `json:"uploaded_at"`
}

type state struct {
	InstallID string   `json:"install_id"`
	Uploads   []Upload `json:"uploads,omitempty"`
}

// maxUploads caps the claim-token history so install.json cannot grow forever. The newest entries are the ones a
// user is still likely to delete; older ones can always be deleted from the report page with a fresh claim.
const maxUploads = 50

var mu sync.Mutex

func path() (string, error) {
	d, err := ConfigDir()
	if err != nil {
		return "", fmt.Errorf("locating config dir: %w", err)
	}
	return filepath.Join(d, "inferometer", "install.json"), nil
}

func load(p string) (state, error) {
	var s state
	b, err := os.ReadFile(p)
	if errors.Is(err, os.ErrNotExist) {
		return s, nil
	}
	if err != nil {
		return s, fmt.Errorf("reading %s: %w", p, err)
	}
	if err := json.Unmarshal(b, &s); err != nil {
		return state{}, fmt.Errorf("parsing %s: %w", p, err)
	}
	return s, nil
}

func save(p string, s state) error {
	if err := os.MkdirAll(filepath.Dir(p), 0o700); err != nil {
		return fmt.Errorf("creating config dir: %w", err)
	}
	b, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return err
	}
	tmp := p + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return fmt.Errorf("writing %s: %w", tmp, err)
	}
	if err := os.Rename(tmp, p); err != nil {
		return fmt.Errorf("replacing %s: %w", p, err)
	}
	return nil
}

// ID returns the install id, creating and persisting it on first use.
func ID() (string, error) {
	mu.Lock()
	defer mu.Unlock()
	p, err := path()
	if err != nil {
		return "", err
	}
	s, err := load(p)
	if err != nil {
		return "", err
	}
	if s.InstallID != "" {
		return s.InstallID, nil
	}
	s.InstallID = uuid.NewString()
	if err := save(p, s); err != nil {
		return "", err
	}
	return s.InstallID, nil
}

// SaveUpload records an upload's claim token (also ensuring an install id exists).
func SaveUpload(u Upload) error {
	mu.Lock()
	defer mu.Unlock()
	p, err := path()
	if err != nil {
		return err
	}
	s, err := load(p)
	if err != nil {
		return err
	}
	if s.InstallID == "" {
		s.InstallID = uuid.NewString()
	}
	if u.UploadedAt.IsZero() {
		u.UploadedAt = time.Now().UTC()
	}
	// Upsert by submission id so a retry does not create a second entry.
	replaced := false
	for i := range s.Uploads {
		if s.Uploads[i].ID == u.ID {
			s.Uploads[i] = u
			replaced = true
			break
		}
	}
	if !replaced {
		s.Uploads = append(s.Uploads, u)
	}
	if len(s.Uploads) > maxUploads {
		s.Uploads = s.Uploads[len(s.Uploads)-maxUploads:]
	}
	return save(p, s)
}

// Uploads lists recorded uploads, oldest first.
func Uploads() ([]Upload, error) {
	mu.Lock()
	defer mu.Unlock()
	p, err := path()
	if err != nil {
		return nil, err
	}
	s, err := load(p)
	return s.Uploads, err
}

// Lookup finds the recorded upload with the given submission id.
func Lookup(id string) (Upload, bool, error) {
	us, err := Uploads()
	if err != nil {
		return Upload{}, false, err
	}
	for _, u := range us {
		if u.ID == id {
			return u, true, nil
		}
	}
	return Upload{}, false, nil
}

// Forget removes a recorded upload (after a successful delete).
func Forget(id string) error {
	mu.Lock()
	defer mu.Unlock()
	p, err := path()
	if err != nil {
		return err
	}
	s, err := load(p)
	if err != nil {
		return err
	}
	out := s.Uploads[:0]
	for _, u := range s.Uploads {
		if u.ID != id {
			out = append(out, u)
		}
	}
	s.Uploads = out
	return save(p, s)
}
