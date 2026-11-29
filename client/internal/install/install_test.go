package install

import (
	"os"
	"path/filepath"
	"testing"
)

func setup(t *testing.T) string {
	d := t.TempDir()
	old := ConfigDir
	ConfigDir = func() (string, error) { return d, nil }
	t.Cleanup(func() { ConfigDir = old })
	return d
}

func TestIDStableAndPerms(t *testing.T) {
	d := setup(t)
	a, err := ID()
	if err != nil || len(a) != 36 {
		t.Fatalf("id %q %v", a, err)
	}
	b, _ := ID()
	if a != b {
		t.Fatal("id not stable")
	}
	st, err := os.Stat(filepath.Join(d, "inferometer", "install.json"))
	if err != nil || st.Mode().Perm() != 0o600 {
		t.Fatalf("perm %v %v", st, err)
	}
}

func TestUploadsRoundTrip(t *testing.T) {
	setup(t)
	id, _ := ID()
	if err := SaveUpload(Upload{ID: "abc", ClaimToken: "tok", URL: "u"}); err != nil {
		t.Fatal(err)
	}
	u, ok, err := Lookup("abc")
	if err != nil || !ok || u.ClaimToken != "tok" || u.UploadedAt.IsZero() {
		t.Fatalf("%+v %v %v", u, ok, err)
	}
	if id2, _ := ID(); id2 != id {
		t.Fatal("install id changed")
	}
	if err := Forget("abc"); err != nil {
		t.Fatal(err)
	}
	if _, ok, _ := Lookup("abc"); ok {
		t.Fatal("still present")
	}
}
