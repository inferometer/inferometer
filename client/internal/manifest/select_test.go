package manifest

import (
	"strings"
	"testing"
)

func ref(id, base string) RefPack {
	return RefPack{ID: id, BaseModel: base, URL: "https://data.inferometer.fyi/refpacks/" + id + ".json.zst", SHA256: strings.Repeat("a", 64)}
}

func fileRef(id, fileSHA string, aliases ...string) RefPack {
	return RefPack{ID: id, BaseModel: "file:" + fileSHA, Aliases: aliases,
		URL: "https://data.inferometer.fyi/refpacks/" + id + ".json.zst", SHA256: strings.Repeat("b", 64)}
}

func TestSelectRefPack(t *testing.T) {
	m := &Manifest{RefPacks: []RefPack{
		ref("other@1", "other-7b"),
		ref("q8@2", "qwen3-8b-Q8_0"), // quant-suffixed file pack
		ref("base@3", "qwen3-8b"),    // exact base pack wins over other spellings
		{ID: "alias@5", BaseModel: "canonical-x", Aliases: []string{"Qwen3 8B Alias"}, URL: "https://example.test/a", SHA256: strings.Repeat("b", 64)},
		{ID: "broken@6", BaseModel: "broken", URL: ""},
		{ID: "unpinned@7", BaseModel: "unpinned", URL: "https://example.test/p", SHA256: "short"},
	}}
	for _, tc := range []struct {
		name, want, wantID string
	}{
		{"exact", "qwen3-8b", "base@3"},
		{"spelling", "Qwen3 8B", "base@3"},
		{"exact other", "other-7b", "other@1"},
		{"quant suffix needs its own entry", "Qwen3-8B-Q4_K_M", ""},
		{"explicit alias", "qwen3-8b-alias", "alias@5"},
		{"no such model", "llama-3-8b", ""},
		{"no candidate", "", ""},
		{"unusable entry", "broken", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := SelectRefPack(m, tc.want)
			if tc.wantID == "" {
				if ok {
					t.Fatalf("selected %+v, want none", got)
				}
				return
			}
			if !ok || got.ID != tc.wantID {
				t.Fatalf("selected %+v (%v), want %s", got, ok, tc.wantID)
			}
			if len(got.SHA256) != 64 || !strings.HasPrefix(got.URL, "https://") {
				t.Fatalf("selected pack lacks a sha256-pinned URL: %+v", got)
			}
		})
	}
}

func TestSelectRefPackFilePackIdentity(t *testing.T) {
	shaA, shaB, shaUnknown := strings.Repeat("a", 64), strings.Repeat("b", 64), strings.Repeat("c", 64)
	m := &Manifest{RefPacks: []RefPack{
		ref("qwen3-8b@1", "qwen3-8b"), // base pack
		fileRef("file:"+shaA+"@1", shaA, "Qwen3-8B-Q8_0", "Qwen3-8B-Q8_0.gguf"),
		fileRef("file:"+shaB+"@1", shaB, "Qwen3-8B-Q4_K_M.gguf"),
	}}
	for _, tc := range []struct {
		name, model, hash, wantID string
	}{
		{"base-model run keeps the base pack", "qwen3-8b", "", "qwen3-8b@1"},
		{"normalized base spelling still prefers base", "Qwen3 8B", "", "qwen3-8b@1"},
		{"file alias selects its file pack", "Qwen3-8B-Q8_0", "", "file:" + shaA + "@1"},
		{"weight-file name selects its file pack", "Qwen3-8B-Q8_0.gguf", "", "file:" + shaA + "@1"},
		{"other weight file selects the other file pack", "Qwen3-8B-Q4_K_M.gguf", "", "file:" + shaB + "@1"},
		{"canonical file identity selects its pack", "file:" + shaA, "", "file:" + shaA + "@1"},
		{"exact hash is strongest over the base pack", "qwen3-8b", shaA, "file:" + shaA + "@1"},
		{"prefixed hash is the same identity", "qwen3-8b", "file:" + shaA, "file:" + shaA + "@1"},
		{"exact hash does not need a model name", "", shaB, "file:" + shaB + "@1"},
		{"unknown hash falls back to the base pack", "qwen3-8b", shaUnknown, "qwen3-8b@1"},
		{"alias does not override a contradicting known hash", "Qwen3-8B-Q8_0", shaUnknown, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := SelectRefPack(m, tc.model, tc.hash)
			if tc.wantID == "" {
				if ok {
					t.Fatalf("selected %+v, want none", got)
				}
				return
			}
			if !ok || got.ID != tc.wantID {
				t.Fatalf("selected %+v (%v), want %s", got, ok, tc.wantID)
			}
		})
	}
}

func TestSelectRefPackAliasCollision(t *testing.T) {
	m := &Manifest{RefPacks: []RefPack{
		fileRef("file:aa@1", strings.Repeat("a", 64), "shared.gguf"),
		fileRef("file:bb@1", strings.Repeat("b", 64), "shared.gguf"),
	}}
	if got, ok := SelectRefPack(m, "shared.gguf"); ok {
		t.Fatalf("colliding alias selected %s by manifest order; want unresolved", got.ID)
	}
	// A base_model with the same spelling is authoritative, not another alias claimant.
	m.RefPacks = append(m.RefPacks, ref("base@1", "shared.gguf"))
	if got, ok := SelectRefPack(m, "shared.gguf"); !ok || got.ID != "base@1" {
		t.Fatalf("base model did not win over colliding aliases: %+v %v", got, ok)
	}
}

func TestSelectRefPackDoesNotUsePrefix(t *testing.T) {
	m := &Manifest{RefPacks: []RefPack{ref("base@1", "qwen3-8b-base")}}
	for _, want := range []string{"qwen3-8b", "qwen3"} {
		if got, ok := SelectRefPack(m, want); ok {
			t.Fatalf("%q selected %s; a prefix must not select another model's pack", want, got.ID)
		}
	}
	if got, ok := SelectRefPack(m, "qwen3-8b-base"); !ok || got.ID != "base@1" {
		t.Fatalf("exact base not selected: %+v %v", got, ok)
	}
}

func TestNormalizeBaseModel(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{"Qwen3-8B", "qwen3-8b"},
		{"qwen3_8b Q8_0", "qwen3-8b-q8-0"},
		{"  /Llama-3.1-8B/  ", "llama-31-8b"},
		{"---", ""},
	} {
		if got := NormalizeBaseModel(tc.in); got != tc.want {
			t.Errorf("NormalizeBaseModel(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}
