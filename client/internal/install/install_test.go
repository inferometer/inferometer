package install

import (
	"os"
	"path/filepath"
	"strconv"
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

func TestSaveUploadPrunesHistory(t *testing.T) {
	setup(t)
	for i := 0; i < maxUploads+5; i++ {
		if err := SaveUpload(Upload{ID: "id-" + strconv.Itoa(i), ClaimToken: "tok", URL: "u"}); err != nil {
			t.Fatal(err)
		}
	}
	us, err := Uploads()
	if err != nil {
		t.Fatal(err)
	}
	if len(us) != maxUploads {
		t.Fatalf("kept %d uploads, want %d", len(us), maxUploads)
	}
	if us[0].ID != "id-5" || us[len(us)-1].ID != "id-54" {
		t.Fatalf("pruned window = %s..%s, want id-5..id-54", us[0].ID, us[len(us)-1].ID)
	}
}

func TestSaveUploadUpsertsByID(t *testing.T) {
	setup(t)
	if err := SaveUpload(Upload{ID: "same", ClaimToken: "old", URL: "u"}); err != nil {
		t.Fatal(err)
	}
	if err := SaveUpload(Upload{ID: "same", ClaimToken: "new", URL: "u"}); err != nil {
		t.Fatal(err)
	}
	us, _ := Uploads()
	if len(us) != 1 || us[0].ClaimToken != "new" {
		t.Fatalf("uploads = %+v, want one entry with the new token", us)
	}
}
