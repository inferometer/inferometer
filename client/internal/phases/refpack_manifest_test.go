package phases

import (
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/manifest"
)

func TestSetFromManifest(t *testing.T) {
	oldPack, oldSHA, oldFile, oldFileSHA := ReferencePack, ReferencePackSHA256, ReferenceFilePack, ReferenceFilePackSHA256
	defer func() {
		ReferencePack, ReferencePackSHA256, ReferenceFilePack, ReferenceFilePackSHA256 = oldPack, oldSHA, oldFile, oldFileSHA
	}()
	m := &manifest.Manifest{RefPacks: []manifest.RefPack{
		{ID: "qwen3-8b@7", BaseModel: "qwen3-8b", URL: "https://data.inferometer.fyi/refpacks/qwen3-8b@7.json.zst", SHA256: strings.Repeat("c", 64)},
	}}
	t.Run("selects from base model", func(t *testing.T) {
		ReferencePack, ReferencePackSHA256, ReferenceFilePack = "", "", ""
		if !setFromManifest(m, refsCandidatesForTest()) {
			t.Fatal("no pack selected")
		}
		if ReferencePack != m.RefPacks[0].URL || ReferencePackSHA256 != m.RefPacks[0].SHA256 {
			t.Fatalf("selection = %q / %q", ReferencePack, ReferencePackSHA256)
		}
	})
	t.Run("explicit win", func(t *testing.T) {
		ReferencePack, ReferencePackSHA256, ReferenceFilePack = "/tmp/explicit.json.zst", "explicit", ""
		if setFromManifest(m, refsCandidatesForTest()) {
			t.Fatal("explicit pack was overridden")
		}
		ReferencePack, ReferenceFilePack = "", "/tmp/file.json.zst"
		if setFromManifest(m, refsCandidatesForTest()) {
			t.Fatal("explicit file pack was overridden")
		}
	})
}

func TestSetFromManifestFilePack(t *testing.T) {
	oldPack, oldSHA, oldFile, oldFileSHA := ReferencePack, ReferencePackSHA256, ReferenceFilePack, ReferenceFilePackSHA256
	defer func() {
		ReferencePack, ReferencePackSHA256, ReferenceFilePack, ReferenceFilePackSHA256 = oldPack, oldSHA, oldFile, oldFileSHA
	}()
	sha := strings.Repeat("a", 64)
	base := manifest.RefPack{ID: "qwen3-8b@7", BaseModel: "qwen3-8b",
		URL: "https://data.inferometer.fyi/refpacks/qwen3-8b@7.json.zst", SHA256: strings.Repeat("c", 64)}
	file := manifest.RefPack{ID: "file:" + sha + "@1", BaseModel: "file:" + sha,
		Aliases: []string{"Qwen3-8B-Q8_0.gguf"},
		URL:     "https://data.inferometer.fyi/refpacks/file-" + sha + "@1.json.zst", SHA256: strings.Repeat("d", 64)}
	m := &manifest.Manifest{RefPacks: []manifest.RefPack{base, file}}
	reset := func() {
		ReferencePack, ReferencePackSHA256, ReferenceFilePack, ReferenceFilePackSHA256 = "", "", "", ""
	}
	for _, tc := range []struct {
		name     string
		cands    []string
		sha      string
		wantBase string
		wantFile string
	}{
		{"base-model run prefers the base pack", []string{"qwen3-8b", "Qwen3-8B-Q8_0.gguf"}, "", base.URL, ""},
		{"alias selects the file pack", []string{"Qwen3-8B-Q8_0.gguf"}, "", "", file.URL},
		{"exact hash beats the base pack", []string{"qwen3-8b"}, sha, "", file.URL},
		{"hash alone is enough", nil, sha, "", file.URL},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reset()
			if !setFromManifest(m, tc.cands, tc.sha) {
				t.Fatal("no pack selected")
			}
			if ReferencePack != tc.wantBase || ReferenceFilePack != tc.wantFile {
				t.Fatalf("base/file = %q / %q, want %q / %q", ReferencePack, ReferenceFilePack, tc.wantBase, tc.wantFile)
			}
			if tc.wantFile != "" && ReferenceFilePackSHA256 != file.SHA256 {
				t.Fatalf("file pack sha pin = %q, want %q", ReferenceFilePackSHA256, file.SHA256)
			}
			if tc.wantBase != "" && ReferencePackSHA256 != base.SHA256 {
				t.Fatalf("base pack sha pin = %q, want %q", ReferencePackSHA256, base.SHA256)
			}
		})
	}
}

func refsCandidatesForTest() []string { return refPackCandidates("Qwen3-8B-Q8_0", "") }

func TestRefPackCandidates(t *testing.T) {
	got := refPackCandidates("Qwen3-8B-Q8_0-00001-of-00002.gguf", "")
	if len(got) < 2 || !strings.EqualFold(got[0], "Qwen3-8B-Q8_0-00001-of-00002.gguf") {
		t.Fatalf("candidates = %q", got)
	}
	found := false
	for _, c := range got {
		if strings.EqualFold(c, "qwen3-8b") {
			found = true
		}
	}
	if !found {
		t.Fatalf("catalog base slug missing: %q", got)
	}
}
