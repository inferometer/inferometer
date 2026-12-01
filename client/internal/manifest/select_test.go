package manifest

import (
	"strings"
	"testing"
)

func ref(id, base string) RefPack {
	return RefPack{ID: id, BaseModel: base, URL: "https://data.inferometer.fyi/refpacks/" + id + ".json.zst", SHA256: strings.Repeat("a", 64)}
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
