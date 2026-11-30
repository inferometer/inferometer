package phases

import (
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/manifest"
)

func TestSetFromManifest(t *testing.T) {
	oldPack, oldSHA, oldFile := ReferencePack, ReferencePackSHA256, ReferenceFilePack
	defer func() { ReferencePack, ReferencePackSHA256, ReferenceFilePack = oldPack, oldSHA, oldFile }()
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
