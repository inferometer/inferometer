package install

import (
	"crypto/ed25519"
	"encoding/base64"
	"os"
	"runtime"
	"strings"
	"testing"
)

func TestIdentityPersistAndSign(t *testing.T) {
	dir := t.TempDir()
	old := ConfigDir
	ConfigDir = func() (string, error) { return dir, nil }
	defer func() { ConfigDir = old }()

	pk1, err := PublicKey()
	if err != nil {
		t.Fatal(err)
	}
	pk2, _ := PublicKey()
	if pk1 != pk2 {
		t.Fatal("public key not stable across calls")
	}
	kp, _ := keyPath()
	st, err := os.Stat(kp)
	if err != nil {
		t.Fatal(err)
	}
	if runtime.GOOS != "windows" && st.Mode().Perm() != 0o600 {
		t.Fatalf("perm %v", st.Mode().Perm())
	}
	if !strings.HasPrefix(kp, dir) {
		t.Fatalf("key not under config dir: %s", kp)
	}
	msg := []byte("hello")
	sig, err := Sign(msg)
	if err != nil {
		t.Fatal(err)
	}
	pub, _ := base64.StdEncoding.DecodeString(pk1)
	sb, _ := base64.StdEncoding.DecodeString(sig)
	if !ed25519.Verify(pub, msg, sb) || ed25519.Verify(pub, []byte("other"), sb) {
		t.Fatal("signature round trip failed")
	}
	// private seed must not appear in the public key string
	raw, _ := os.ReadFile(kp)
	if strings.TrimSpace(string(raw)) == pk1 {
		t.Fatal("private key equals public key")
	}
}
