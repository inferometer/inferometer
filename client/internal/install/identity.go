package install

import (
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// The per-install ed25519 identity lives next to install.json as identity.key (mode 0600, base64
// of the 32-byte seed). The private key never leaves the machine and is never printed. It gives
// continuity across uploads (claim/delete without bearer tokens, per-key limits); it is not proof
// of an unmodified client (ARCHITECTURE §6).

func keyPath() (string, error) {
	p, err := path()
	if err != nil {
		return "", err
	}
	return filepath.Join(filepath.Dir(p), "identity.key"), nil
}

func loadOrCreateKey() (ed25519.PrivateKey, error) {
	kp, err := keyPath()
	if err != nil {
		return nil, err
	}
	b, err := os.ReadFile(kp)
	if err == nil {
		seed, derr := base64.StdEncoding.DecodeString(strings.TrimSpace(string(b)))
		if derr != nil || len(seed) != ed25519.SeedSize {
			return nil, fmt.Errorf("%s is corrupt (delete it to generate a new identity)", kp)
		}
		return ed25519.NewKeyFromSeed(seed), nil
	}
	if !errors.Is(err, os.ErrNotExist) {
		return nil, fmt.Errorf("reading identity key: %w", err)
	}
	if err := os.MkdirAll(filepath.Dir(kp), 0o700); err != nil {
		return nil, fmt.Errorf("creating config dir: %w", err)
	}
	_, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		return nil, err
	}
	tmp := kp + ".tmp"
	if err := os.WriteFile(tmp, []byte(base64.StdEncoding.EncodeToString(priv.Seed())+"\n"), 0o600); err != nil {
		return nil, fmt.Errorf("writing identity key: %w", err)
	}
	if err := os.Rename(tmp, kp); err != nil {
		return nil, fmt.Errorf("installing identity key: %w", err)
	}
	return priv, nil
}

// PublicKey returns the install's base64 (std) ed25519 public key, creating the keypair on first use.
func PublicKey() (string, error) {
	mu.Lock()
	defer mu.Unlock()
	k, err := loadOrCreateKey()
	if err != nil {
		return "", err
	}
	return base64.StdEncoding.EncodeToString(k.Public().(ed25519.PublicKey)), nil
}

// Sign signs msg with the install key and returns the base64 (std) signature.
func Sign(msg []byte) (string, error) {
	mu.Lock()
	defer mu.Unlock()
	k, err := loadOrCreateKey()
	if err != nil {
		return "", err
	}
	return base64.StdEncoding.EncodeToString(ed25519.Sign(k, msg)), nil
}
